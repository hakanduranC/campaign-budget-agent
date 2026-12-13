"""One narrow interface for every model call, so stages never talk to a provider directly.

Backends:
  anthropic         Anthropic API through the official SDK (billed; pilot and final run)
  claude_agent_sdk  Claude Agent SDK on the developer's Claude login (development tests, not billed)

Every call is keyed by sha256(model, prompt version, system, prompt, schema, effort, picture hashes).
The backend is deliberately not part of the key: an answer bought through the batch API is replayed by
the online pipeline. A cache hit costs nothing, which makes runs repeatable on the same machine.
The cache lives in .cache/ at the repo root and is never part of code.zip.
"""

import asyncio
import base64
import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from runtime import paths
from runtime.envfile import read_env_file
from runtime.usage import PRICES_PER_MTOK, BudgetExceeded, UsageLedger

BACKENDS = ("anthropic", "claude_agent_sdk")
_LOG_LOCK = threading.Lock()


@dataclass(frozen=True)
class LLMRequest:
    stage: str  # pipeline stage name, recorded in the usage ledger and the trace
    model: str
    system: str
    prompt: str
    schema: type[BaseModel]  # structured output contract
    prompt_version: str
    max_tokens: int = 8000
    effort: str | None = None  # output_config.effort for the API backend; None keeps the model default
    images: tuple[tuple[str, str, str], ...] = ()  # (media type, absolute file path, label) shown before the prompt

    def cache_key(self) -> str:
        parts: list = [self.model, self.prompt_version, self.system, self.prompt, self.schema.model_json_schema()]
        if self.effort:
            parts.append({"effort": self.effort})
        if self.images:
            parts.append([[label, hashlib.sha256(Path(path).read_bytes()).hexdigest()] for _, path, label in self.images])
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMResponse:
    data: dict | None  # validated structured output, None when refused or failed
    input_tokens: int
    output_tokens: int
    cached: bool = False
    refused: bool = False
    error: str | None = None
    billable_input: int | None = None  # input tokens at full-price equivalent (cache reads 0.1x, writes 1.25x)


class LLMClient(Protocol):
    backend: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


def image_blocks(request: LLMRequest) -> list[dict]:
    """Each image as a label line followed by the picture (Messages API content blocks)."""
    blocks: list[dict] = []
    for media_type, path, label in request.images:
        blocks.append({"type": "text", "text": label})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                   "data": base64.standard_b64encode(Path(path).read_bytes()).decode("ascii")}})
    return blocks


class CachedClient:
    """Wraps a backend with the replay cache and the usage ledger."""

    def __init__(self, inner: "LLMClient", ledger: UsageLedger, cache_dir: Path | None = None) -> None:
        self.inner = inner
        self.backend = inner.backend
        self.ledger = ledger
        self.cache_dir = cache_dir or (paths.CACHE_DIR / "llm")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cached(self, request: LLMRequest) -> bool:
        return (self.cache_dir / f"{request.cache_key()}.json").exists()

    def complete(self, request: LLMRequest) -> LLMResponse:
        path = self.cache_dir / f"{request.cache_key()}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(saved["data"], saved["input_tokens"], saved["output_tokens"], cached=True)
        billed = self.backend == "anthropic"
        reserved = self.ledger.reserve(request.model, self._input_estimate(request), request.max_tokens // 2) if billed else None
        try:
            response = self.inner.complete(request)
        finally:
            if reserved is not None:
                self.ledger.release(reserved)
        self._keep(request, response, billed, Decimal(1), "online")
        return response

    @staticmethod
    def _input_estimate(request: LLMRequest) -> int:
        """Rough input tokens: prompt, system, the schema text and about 1,600 tokens per picture."""
        schema = len(json.dumps(request.schema.model_json_schema()))
        return (len(request.prompt) + len(request.system) + schema) // 3 + 1600 * len(request.images)

    def prefill(self, requests: list[LLMRequest]) -> tuple[int, int]:
        """Answer the uncached requests through the half-price batch API and store them in the replay cache.

        Returns (answers stored, requests left without an answer). Later runs replay the stored answers.
        """
        todo = {r.cache_key(): r for r in requests if not self.cached(r)}
        if not todo:
            return 0, 0
        half = Decimal("0.5")
        unpriced = sorted({r.model for r in todo.values()} - set(PRICES_PER_MTOK))
        if unpriced:
            raise BudgetExceeded(f"no price is known for {unpriced}; a billed batch cannot be budgeted")
        expected = sum((self.ledger.estimate_cost(r.model, self._input_estimate(r), 1500) for r in todo.values()),
                       Decimal(0)) * half
        with self.ledger._lock:
            projected = self.ledger.prior_usd + self.ledger.billed_usd + self.ledger.reserved_usd + expected
        if projected > self.ledger.max_api_usd:
            raise BudgetExceeded(f"batch of {len(todo)} requests is estimated at {expected:.2f} USD and would pass the "
                                 f"ceiling of {self.ledger.max_api_usd} USD")
        stored = 0

        def keep(key: str, response: LLMResponse) -> None:
            nonlocal stored
            self._keep(todo[key], response, True, half, "batch")
            stored += response.data is not None

        self.inner.batch(todo, self.cache_dir.parent / "batches", keep)
        return stored, len(todo) - stored

    def _keep(self, request: LLMRequest, response: LLMResponse, billed: bool, price_factor: Decimal, mode: str) -> None:
        record = self.ledger.record(request.stage, self.backend, request.model, response.input_tokens,
                                    response.output_tokens, billed=billed, billable_input=response.billable_input,
                                    price_factor=price_factor)
        with _LOG_LOCK, (self.cache_dir.parent / "usage_log.jsonl").open("a", encoding="utf-8") as log:
            # every real call ever made, so the usage report covers all runs and not only the last one
            log.write(json.dumps({"at": datetime.now(UTC).isoformat(timespec="seconds"), "stage": record.stage,
                                  "backend": record.backend, "model": record.model, "mode": mode,
                                  "input_tokens": record.input_tokens, "output_tokens": record.output_tokens,
                                  "cost_usd": str(record.cost_usd), "billed": record.billed,
                                  "ok": response.data is not None, "error": (response.error or "")[:120]}) + "\n")
        if response.data is not None:
            path = self.cache_dir / f"{request.cache_key()}.json"
            path.write_text(json.dumps({"data": response.data, "input_tokens": response.input_tokens,
                                        "output_tokens": response.output_tokens, "model": request.model,
                                        "backend": self.backend, "mode": mode, "stage": request.stage}), encoding="utf-8")


class DeferringClient:
    """Replays cached answers and sets aside the uncached requests of one stage for a batch.

    Running the pipeline with this client collects exactly the requests that stage still needs;
    the case meanwhile continues on its fallback path, and that provisional result is thrown away.
    A request of another stage that is not in the cache is answered online: it is a stage that an
    earlier pass has already batched (a rare retry) or a small stage that is never batched.
    """

    def __init__(self, inner: CachedClient, stage: str) -> None:
        self.inner, self.backend, self.stage = inner, inner.backend, stage
        self.pending: dict[str, LLMRequest] = {}
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.stage != self.stage or self.inner.cached(request):
            return self.inner.complete(request)
        with self._lock:
            self.pending[request.cache_key()] = request
        return LLMResponse(None, 0, 0, error="deferred to the batch")


class AnthropicClient:
    """Anthropic API. The key is read from .env into memory and passed to the SDK directly."""

    backend = "anthropic"

    def __init__(self) -> None:
        import anthropic

        key = read_env_file(paths.ENV_FILE).get("ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=key, max_retries=4) if key else anthropic.Anthropic(max_retries=4)
        self.too_large: set[type[BaseModel]] = set()  # schemas the API refused to compile for structured outputs

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.schema not in self.too_large:
            response = self._constrained(request)
            if response is not None:
                return response
            self.too_large.add(request.schema)
        return self._json_text(request)

    def _content(self, request: LLMRequest) -> list[dict]:
        return image_blocks(request) + [{"type": "text", "text": request.prompt}]

    @staticmethod
    def _tokens(usage: object) -> tuple[int, int, int]:
        """(all input tokens, output tokens, input tokens at full-price equivalent)."""
        read = getattr(usage, "cache_read_input_tokens", 0) or 0
        written = getattr(usage, "cache_creation_input_tokens", 0) or 0
        billable = usage.input_tokens + round(read * 0.1) + round(written * 1.25)
        return usage.input_tokens + read + written, usage.output_tokens, billable

    @staticmethod
    def _system(text: str) -> list[dict]:
        # The system text is the same for every case of a stage, so it is marked for prompt caching.
        return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]

    def _constrained(self, request: LLMRequest) -> LLMResponse | None:
        """Structured outputs (the API guarantees the schema). None means: the schema is too large for it."""
        import anthropic

        extra = {"output_config": {"effort": request.effort}} if request.effort else {}
        try:
            response = self.client.messages.parse(
                model=request.model, max_tokens=request.max_tokens, system=self._system(request.system),
                messages=[{"role": "user", "content": self._content(request)}],
                output_format=request.schema, **extra,
            )
        except anthropic.BadRequestError as error:
            if "grammar is too large" in str(error) or "too complex" in str(error):
                return None
            return LLMResponse(None, 0, 0, error=f"api error: BadRequestError: {str(error)[:200]}")
        except anthropic.APIError as error:  # network or rate limit after the SDK's own retries
            return LLMResponse(None, 0, 0, error=f"api error: {type(error).__name__}: {str(error)[:200]}")
        tokens_in, tokens_out, billable = self._tokens(response.usage)
        if response.stop_reason == "refusal":
            return LLMResponse(None, tokens_in, tokens_out, refused=True, error="refusal", billable_input=billable)
        parsed = response.parsed_output
        if parsed is None:
            return LLMResponse(None, tokens_in, tokens_out, error=f"no parsed output ({response.stop_reason})",
                               billable_input=billable)
        return LLMResponse(parsed.model_dump(mode="json"), tokens_in, tokens_out, billable_input=billable)

    def _text_params(self, request: LLMRequest) -> dict:
        """Request for JSON-as-text mode: the schema is given in the system text and checked by code."""
        system = (request.system + "\n\nOutput format: reply with one JSON object only (no prose, no code fence) "
                  "that is valid against this JSON Schema. Use [] for lists with no items.\n"
                  + json.dumps(request.schema.model_json_schema(), separators=(",", ":")))
        params = {"model": request.model, "max_tokens": request.max_tokens, "system": self._system(system),
                  "messages": [{"role": "user", "content": self._content(request)}]}
        if request.effort:
            params["output_config"] = {"effort": request.effort}
        return params

    @staticmethod
    def _parse_text(message: object, request: LLMRequest) -> tuple[dict | None, str, str | None]:
        """(validated data or None, raw text, problem)."""
        from pydantic import ValidationError

        text = "".join(block.text for block in message.content if block.type == "text")
        body = text[text.find("{"): text.rfind("}") + 1]
        try:
            parsed = request.schema.model_validate_json(body)
            return parsed.model_dump(mode="json"), text, None
        except ValidationError as error:
            # In text mode a model often leaves out a field whose value is null. Fill those and check again.
            missing = [e["loc"] for e in error.errors() if e["type"] == "missing"]
            if missing and len(missing) == len(error.errors()):
                try:
                    data = json.loads(body)
                    for loc in missing:
                        node = data
                        for step in loc[:-1]:
                            node = node[step]
                        node[loc[-1]] = None
                    parsed = request.schema.model_validate(data)
                    return parsed.model_dump(mode="json"), text, None
                except (ValidationError, json.JSONDecodeError, KeyError, IndexError, TypeError) as second:
                    error = second if isinstance(second, ValidationError) else error
            return None, text, f"invalid JSON for the schema ({message.stop_reason}): {str(error)[:1500]}"

    def _json_text(self, request: LLMRequest) -> LLMResponse:
        """Fallback for large schemas: the model writes JSON as text, code validates it, one repair turn."""
        import anthropic

        params = self._text_params(request)
        tokens_in = tokens_out = billable = 0
        problem = "no output"
        for _attempt in range(2):
            try:
                response = self.client.messages.create(**params)
            except anthropic.APIError as error:
                return LLMResponse(None, tokens_in, tokens_out, billable_input=billable,
                                   error=f"api error: {type(error).__name__}: {str(error)[:200]}")
            used_in, used_out, used_billable = self._tokens(response.usage)
            tokens_in, tokens_out, billable = tokens_in + used_in, tokens_out + used_out, billable + used_billable
            if response.stop_reason == "refusal":
                return LLMResponse(None, tokens_in, tokens_out, refused=True, error="refusal", billable_input=billable)
            data, text, problem = self._parse_text(response, request)
            if data is not None:
                return LLMResponse(data, tokens_in, tokens_out, billable_input=billable)
            params["messages"] = [params["messages"][0], {"role": "assistant", "content": text or "(empty)"},
                                  {"role": "user", "content": f"That reply was not valid against the schema: {problem}\n"
                                                              "Reply again with the corrected JSON object only."}]
        return LLMResponse(None, tokens_in, tokens_out, error=(problem or "")[:300], billable_input=billable)

    def batch(self, requests: dict[str, LLMRequest], state_dir: Path, keep, poll_seconds: int = 30) -> None:
        """Run many requests through the Message Batches API (half price, asynchronous).

        Requests are split into batches of at most about 50 MB (pictures make requests large). Each batch
        id is saved in `state_dir`, so an interrupted wait can be picked up by calling this again with the
        same requests. `keep(key, response)` is called for every answer (it stores and accounts for it);
        a batch is marked collected only after all of its answers were kept. A request that failed or
        gave invalid JSON is kept with data None and is simply tried online later.
        """
        import time

        import anthropic

        state_dir.mkdir(parents=True, exist_ok=True)
        open_batches: list[tuple[str, Path, list[str]]] = []  # (batch id, state file, keys)
        waiting = dict(requests)
        for saved in sorted(state_dir.glob("*.json")):
            record = json.loads(saved.read_text(encoding="utf-8"))
            keys = [k for k in record["keys"] if k in waiting]
            if not record.get("collected") and keys:
                open_batches.append((record["id"], saved, keys))
                for key in keys:
                    del waiting[key]
                print(f"resuming batch {record['id']} ({len(keys)} requests)")
        chunk: dict[str, LLMRequest] = {}
        size = 0

        def submit() -> None:
            created = self.client.messages.batches.create(
                requests=[{"custom_id": key, "params": self._text_params(request)} for key, request in chunk.items()])
            state = state_dir / f"{created.id}.json"
            state.write_text(json.dumps({"id": created.id, "keys": sorted(chunk), "collected": False}), encoding="utf-8")
            open_batches.append((created.id, state, sorted(chunk)))
            print(f"submitted batch {created.id} with {len(chunk)} requests (about {size / 1e6:.1f} MB)", flush=True)

        for key, request in waiting.items():
            weight = len(request.prompt) + len(request.system) + sum(
                Path(path).stat().st_size * 4 // 3 for _, path, _ in request.images)
            if chunk and (size + weight > 50_000_000 or len(chunk) >= 2000):
                submit()
                chunk, size = {}, 0
            chunk[key] = request
            size += weight
        if chunk:
            submit()

        for batch_id, state, keys in open_batches:
            while True:
                try:
                    status = self.client.messages.batches.retrieve(batch_id)
                except anthropic.APIError as error:  # a network hiccup while waiting is not a reason to give up
                    print(f"  batch {batch_id}: status check failed ({type(error).__name__}), trying again", flush=True)
                    time.sleep(poll_seconds)
                    continue
                if status.processing_status == "ended":
                    break
                counts = status.request_counts
                print(f"  batch {batch_id}: processing {counts.processing}, succeeded {counts.succeeded}, "
                      f"errored {counts.errored}", flush=True)
                time.sleep(poll_seconds)
            for entry in self.client.messages.batches.results(batch_id):
                request = requests.get(entry.custom_id)
                if request is None:
                    continue
                if entry.result.type != "succeeded":
                    keep(entry.custom_id, LLMResponse(None, 0, 0, error=f"batch result: {entry.result.type}"))
                    continue
                message = entry.result.message
                tokens_in, tokens_out, billable = self._tokens(message.usage)
                if message.stop_reason == "refusal":
                    keep(entry.custom_id, LLMResponse(None, tokens_in, tokens_out, refused=True, error="refusal",
                                                      billable_input=billable))
                    continue
                data, _text, problem = self._parse_text(message, request)
                keep(entry.custom_id, LLMResponse(data, tokens_in, tokens_out, error=(problem or "")[:300] or None,
                                                  billable_input=billable))
            record = json.loads(state.read_text(encoding="utf-8"))
            record["collected"] = True  # only now: every answer of this batch has been stored and accounted for
            state.write_text(json.dumps(record), encoding="utf-8")


class AgentSdkClient:
    """Claude Agent SDK on the local Claude login: one isolated turn, no tools, no settings.

    Development only. It never sees ANTHROPIC_API_KEY because this project keeps the key out of
    the process environment, so the SDK uses the subscription login instead of API credit.
    """

    backend = "claude_agent_sdk"

    def complete(self, request: LLMRequest) -> LLMResponse:
        return asyncio.run(self._complete(request))

    async def _complete(self, request: LLMRequest) -> LLMResponse:
        from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

        options = ClaudeAgentOptions(
            model=request.model,
            system_prompt=request.system,
            setting_sources=[],
            max_turns=4,
            disallowed_tools=["Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebSearch", "WebFetch", "Agent"],
            env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "ENABLE_CLAUDEAI_MCP_SERVERS": "false"},
            output_format={"type": "json_schema", "schema": request.schema.model_json_schema()},
        )
        prompt: object = request.prompt
        if request.images:
            content = image_blocks(request) + [{"type": "text", "text": request.prompt}]

            async def stream():
                yield {"type": "user", "message": {"role": "user", "content": content}}

            prompt = stream()
        result: ResultMessage | None = None
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, ResultMessage):
                result = message
        if result is None:
            return LLMResponse(None, 0, 0, error="no result message")
        usage = result.usage or {}
        tokens_in = sum(usage.get(k, 0) or 0 for k in ("input_tokens", "cache_read_input_tokens",
                                                       "cache_creation_input_tokens"))
        tokens_out = usage.get("output_tokens", 0) or 0
        if result.is_error or result.structured_output is None:
            return LLMResponse(None, tokens_in, tokens_out, error=f"agent sdk: {result.subtype}")
        data = request.schema.model_validate(result.structured_output).model_dump(mode="json")
        return LLMResponse(data, tokens_in, tokens_out)


def make_client(backend: str, ledger: UsageLedger, cache_dir: Path | None = None) -> CachedClient:
    if backend == "anthropic":
        return CachedClient(AnthropicClient(), ledger, cache_dir)
    if backend == "claude_agent_sdk":
        return CachedClient(AgentSdkClient(), ledger, cache_dir)
    raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")


def default_ledger() -> UsageLedger:
    """Ledger with the ceiling from .env (MAX_API_USD, default 20) and the API spend of all earlier runs."""
    ceiling = read_env_file(paths.ENV_FILE).get("MAX_API_USD", "20")
    prior = Decimal(0)
    log = paths.CACHE_DIR / "usage_log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("billed"):
                prior += Decimal(entry["cost_usd"])
    return UsageLedger(max_api_usd=Decimal(ceiling), prior_usd=prior)
