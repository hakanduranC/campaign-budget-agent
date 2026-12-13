"""Track estimated model costs and reserve budget for requests in progress.

The usage report aggregates logged calls across runs. Actual token counts can differ
from the estimates used to reserve budget.
"""

import threading
from dataclasses import dataclass, field
from decimal import Decimal

# USD per million tokens (input, output). Cached reference values; confirm before the final run.
PRICES_PER_MTOK: dict[str, tuple[Decimal, Decimal]] = {
    "claude-opus-5-5": (Decimal(4), Decimal(20)),
    "claude-sonnet-5-5": (Decimal(2), Decimal(10)),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}


class BudgetExceeded(RuntimeError):
    """Raised before a call that would cross the spending ceiling."""


@dataclass
class UsageRecord:
    stage: str
    backend: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    billed: bool  # False for subscription or CLI backends that do not draw API credit


@dataclass
class UsageLedger:
    max_api_usd: Decimal = Decimal(20)
    prior_usd: Decimal = Decimal(0)  # API spend of earlier runs (from the usage log), counted against the ceiling
    records: list[UsageRecord] = field(default_factory=list)
    reserved_usd: Decimal = Decimal(0)  # cost of calls in flight, so parallel calls cannot overshoot
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @staticmethod
    def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Decimal:
        price_in, price_out = PRICES_PER_MTOK.get(model, (Decimal(0), Decimal(0)))
        return (price_in * input_tokens + price_out * output_tokens) / Decimal(1_000_000)

    @property
    def billed_usd(self) -> Decimal:
        return sum((r.cost_usd for r in self.records if r.billed), Decimal(0))

    def reserve(self, model: str, expected_input: int, expected_output: int) -> Decimal:
        """Reserve the estimated cost of a billed call before it starts. Unknown prices are refused."""
        if model not in PRICES_PER_MTOK:
            raise BudgetExceeded(f"no price is known for {model!r}; a billed call cannot be budgeted")
        estimate = self.estimate_cost(model, expected_input, expected_output)
        with self._lock:
            projected = self.prior_usd + self.billed_usd + self.reserved_usd + estimate
            if projected > self.max_api_usd:
                raise BudgetExceeded(
                    f"projected API spend {projected:.4f} USD exceeds the ceiling {self.max_api_usd} USD")
            self.reserved_usd += estimate
        return estimate

    def release(self, estimate: Decimal) -> None:
        with self._lock:
            self.reserved_usd -= estimate

    def check_budget(self, model: str, expected_input: int, expected_output: int) -> None:
        self.release(self.reserve(model, expected_input, expected_output))

    def record(self, stage: str, backend: str, model: str, input_tokens: int, output_tokens: int,
               billed: bool, billable_input: int | None = None, price_factor: Decimal = Decimal(1)) -> UsageRecord:
        priced_input = input_tokens if billable_input is None else billable_input
        cost = self.estimate_cost(model, priced_input, output_tokens) * price_factor if billed else Decimal(0)
        rec = UsageRecord(stage, backend, model, input_tokens, output_tokens, cost, billed)
        with self._lock:
            self.records.append(rec)
        return rec

    def totals_by_model(self) -> dict[tuple[str, str], dict[str, object]]:
        out: dict[tuple[str, str], dict[str, object]] = {}
        for r in self.records:
            row = out.setdefault((r.backend, r.model), {"calls": 0, "input_tokens": 0,
                                                        "output_tokens": 0, "cost_usd": Decimal(0)})
            row["calls"] += 1
            row["input_tokens"] += r.input_tokens
            row["output_tokens"] += r.output_tokens
            row["cost_usd"] += r.cost_usd
        return out
