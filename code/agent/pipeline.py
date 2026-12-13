"""Runs the agent pipeline for a list of requests and writes output.csv plus one trace per case.

Stages per case:
  M  media cards       one description per media file, reused by every case             (vision model)
  A1 evidence loader   records visible at as_of, limit versions resolved                  (code)
  A2 text compiler     free text -> typed items with quotes                              (model)
  A2b test terms       prices, sample sizes and dates of a proposed test, with quotes    (model)
  A3 grounding         quotes, ids, subjects and amounts checked                          (code)
  G  creative gate     the media that would run against the stated requirements          (vision model)
  E  plan engine       metrics, statuses, allocation, test numbers                        (code)
  W  writer            rationale, comparisons, creative recommendations                   (model)
  V  validation        ids and budget fields of the written parts                         (code)
With no client the engine uses structured columns only and a template rationale.
A failed or refused model call never stops the batch, and it fails closed: when the request text
could not be compiled nothing is funded, when a needed creative check gave no answer the placements
under that requirement are held, and the case is marked REVIEW.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from agent.compiler import terms
from agent.compiler.compile import CompileResult, compile_case
from agent.compiler.spec import EMPTY_SPEC
from agent.data.loader import build_pack, load_requests, money
from agent.data.repository import Repository
from agent.engine.plan import build_options, decide
from agent.gate import creative
from agent.media import describe
from agent.output.csv_writer import write_output
from agent.output.render import output_row
from agent.rules import Rulebook
from agent.writer import write
from runtime import paths
from runtime.llm import LLMClient
from runtime.usage import BudgetExceeded

PIPELINE_VERSION = "phase6-compile-gate-writer"
ALL_STAGES = ("media", "compile", "gate", "writer")


@dataclass
class Settings:
    client: LLMClient | None = None
    gate_client: LLMClient | None = None  # defaults to `client`
    compile_model: str = "claude-sonnet-5-5"
    gate_model: str = "claude-sonnet-5-5"
    writer_model: str = "claude-sonnet-5-5"
    effort: str | None = None
    stages: tuple[str, ...] = ALL_STAGES
    review: list[str] = field(default_factory=list)


def media_cache_root() -> Path:
    return paths.CACHE_DIR / "media"


def _guarded(call):
    """Run one model stage. Returns (value, error); a budget stop or any exception becomes the error."""
    try:
        return call(), None
    except BudgetExceeded as exc:
        return None, f"budget guard: {exc}"
    except Exception as exc:  # noqa: BLE001 - a failed call must not stop the batch
        return None, f"{type(exc).__name__}: {exc}"


def process(pack, rules: Rulebook, settings: Settings, media_root: Path, cards: dict | None = None) -> tuple[dict, dict]:
    """One case from evidence pack to output row and trace."""
    review: list[str] = []
    result = CompileResult(EMPTY_SPEC)
    compile_failed = False
    if settings.client is not None and "compile" in settings.stages:
        compiled, error = _guarded(lambda: compile_case(pack, settings.client, settings.compile_model, settings.effort))
        error = error or compiled.error
        result = CompileResult(EMPTY_SPEC, error=error) if error else compiled
        if error:
            compile_failed = True
            review.append("the request text could not be compiled, so no spend is authorized")
    spec = result.spec

    test_terms, terms_error = None, None
    if settings.client is not None and "compile" in settings.stages and not compile_failed and terms.needed(spec, result.rejected):
        answer, terms_error = _guarded(lambda: terms.read_terms(pack, settings.client, settings.compile_model, settings.effort))
        if answer is not None:
            test_terms, terms_error = answer
        if terms_error:
            review.append("the test prices and dates could not be read; test numbers are not reported")

    gate_result, gate_error, gate_ran, gate_shown = None, None, False, []
    gate_client = settings.gate_client or settings.client
    blocks: dict = {}
    if compile_failed:
        # Fail closed: without the text facts no placement can be shown to be allowed, so nothing is funded.
        blocks = {(o.ad_id, o.scope_id): ["text_constraints_not_read: the request text could not be compiled"]
                  for o in build_options(pack, spec)}
    elif gate_client is not None and "gate" in settings.stages and creative.needs_gate(spec):
        pairs = [(o.ad_id, o.scope_id) for o in build_options(pack, spec)]
        gate_ran = True
        answer, gate_error = _guarded(
            lambda: creative.run_gate(pack, spec, pairs, media_root, gate_client, settings.gate_model, settings.effort))
        if answer is not None:
            gate_result, gate_error, gate_shown = answer
        if gate_error:
            review.append("creative requirements could not be checked against the media; the placements under them are held")
            blocks = creative.unchecked(pack, spec, pairs)
        else:
            blocks = creative.blocked_ads(gate_result)
            review += [f"creative check: {note}" for note in creative.unverified(gate_result)]

    decision = decide(pack, spec, rules, blocks, test_terms)
    funded = {a["ad_variant_id"] for a in decision.allocations}
    decision.notes += [f"{ad_id} may run only with the approved edit: {edit}"
                       for ad_id, edit in creative.needs_approved_edit(gate_result).items() if ad_id in funded]
    row = output_row(pack, decision)

    written_error, removed = None, []
    if settings.client is not None and "writer" in settings.stages:
        answer, written_error = _guarded(
            lambda: write.write_case(pack, spec, decision, gate_result, media_root, settings.client,
                                     settings.writer_model, settings.effort, cards))
        written = None
        if answer is not None:
            written, written_error = answer
        if written is not None:
            removed = write.apply(written, row, pack, decision)
        else:
            review.append("the explanation was written from a template")

    trace = _trace(pack, result, decision, row, settings, gate_ran, gate_result, gate_error, written_error, removed, review)
    trace["steps"][1]["test_terms"] = test_terms.model_dump() if test_terms else None
    trace["steps"][1]["test_terms_error"] = terms_error
    trace["steps"][2]["pictures_shown"] = [
        {"label": p["label"], "ads": p.get("ads", []),
         "file": str(Path(p["file"]).relative_to(media_cache_root())) if Path(p["file"]).is_relative_to(
             media_cache_root()) else p["file"]} for p in gate_shown]
    return row, trace


def media_cards(packs: list, settings: Settings, media_root: Path, workers: int) -> dict:
    """One description per distinct media file of the cases (stage M). Keyed by content hash."""
    if settings.client is None or "media" not in settings.stages:
        return {}
    distinct = {}
    for pack in packs:
        for ad in pack.ads:
            for asset in creative.ad_assets(ad, media_root):
                distinct[asset.sha256] = asset

    def one(asset):
        card, _error = _guarded(lambda: describe.describe(asset, settings.client, settings.gate_model, settings.effort))
        return asset.sha256, card

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return {sha: card for sha, card in pool.map(one, distinct.values()) if card is not None}


def failed_case(pack, reason: str) -> tuple[dict, dict]:
    """A valid row that funds nothing, for a case the pipeline could not process."""
    req = pack.request
    row = {"case_id": req.case_id, "allocations_json": [], "unallocated_budget_usd": money(req.budget_usd),
           "decision_metrics_json": [], "creative_recommendations_json": [], "comparisons_json": [],
           "evidence_refs_json": [{"source_id": req.case_id, "detail": "The request could not be processed."}],
           "rationale": "No spend is authorized because this request could not be processed. The full budget stays unallocated."}
    trace = {"case_id": req.case_id, "as_of": req.as_of.isoformat(), "objective": req.objective,
             "pipeline_version": PIPELINE_VERSION, "steps": [], "status": "REVIEW",
             "review_reasons": [f"processing failed: {reason[:300]}"],
             "output_row_sha256": hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()}
    return row, trace


def run(requests_csv: Path, dataset_dir: Path, output_csv: Path, trace_dir: Path, rules: Rulebook,
        limit: int | None = None, client: LLMClient | None = None, model: str | None = None,
        workers: int = 6, only: set[str] | None = None, settings: Settings | None = None) -> list[dict]:
    repo = Repository(dataset_dir)
    problems = repo.integrity_problems()
    if problems:
        raise RuntimeError("dataset integrity check failed: " + "; ".join(problems[:5]))
    if settings is None:  # older call style: compile only
        settings = Settings(client=client, compile_model=model or "claude-sonnet-5-5", stages=("compile",))
    settings.stages = tuple(settings.stages)
    requests = [r for r in load_requests(requests_csv) if not only or r.case_id in only][:limit]
    packs = [build_pack(repo, request) for request in requests]
    cards = media_cards(packs, settings, dataset_dir, workers)

    def one(pack) -> tuple[dict, dict]:
        try:
            return process(pack, rules, settings, dataset_dir, cards)
        except Exception as exc:  # noqa: BLE001 - one broken case must not lose the other rows
            return failed_case(pack, f"{type(exc).__name__}: {exc}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(one, packs))
    trace_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row, trace in done:
        rows.append(row)
        (trace_dir / f"{row['case_id']}.json").write_text(json.dumps(trace, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_output(rows, output_csv)
    return rows


def _trace(pack, result: CompileResult, decision, row: dict, settings: Settings, gate_ran: bool, gate_result,
           gate_error, written_error, removed: list[str], review: list[str]) -> dict:
    req = pack.request
    spec_items = {name: items for name, items in result.spec.model_dump().items() if items}
    uses_model = settings.client is not None
    return {
        "case_id": req.case_id,
        "as_of": req.as_of.isoformat(),
        "objective": req.objective,
        "pipeline_version": PIPELINE_VERSION,
        "steps": [
            {"step": "evidence_loader", "scopes": len(pack.scopes), "deliveries": len(pack.deliveries),
             "retrieved_by": sorted({d.retrieved_by for d in pack.deliveries}),
             "reports_after_cutoff": sum(not r.visible for r in pack.outcome_reports + pack.secondary_reports),
             "limit_states": {lim.limit_id: lim.state for lim in pack.ad_limits},
             "brief": pack.brief_path},
            {"step": "text_compiler", "model": settings.compile_model if uses_model and "compile" in settings.stages else None,
             "cached": result.cached, "error": result.error,
             "tokens_in": result.tokens[0], "tokens_out": result.tokens[1],
             "items": spec_items, "rejected_by_grounding": result.rejected},
            {"step": "creative_gate", "ran": gate_ran, "model": settings.gate_model if gate_ran else None,
             "error": gate_error, "checks": gate_result.model_dump()["checks"] if gate_result else [],
             "asset_notes": gate_result.model_dump()["asset_notes"] if gate_result else []},
            {"step": "options", "items": [
                {"ad_id": o.ad_id, "scope_id": o.scope_id, "deliveries": o.delivery_ids,
                 "outcome_reports": [r.report_id for r in o.outcome_reports],
                 "secondary_reports": [r.report_id for r in o.secondary_reports],
                 "spend_usd": str(o.spend), "outcomes": o.outcomes, "secondary": [o.sec_num, o.sec_den],
                 "rank": None if o.rank is None else float(o.rank),
                 "pooling": o.pooling, "bounds": o.bounds, "extra_checks": o.extra_checks,
                 "fundable": o.fundable, "blockers": o.blockers} for o in decision.options]},
            {"step": "allocation", "allocations": row["allocations_json"],
             "unallocated_budget_usd": row["unallocated_budget_usd"], "rules_fired": decision.rules_fired,
             "notes": decision.notes, "test_plan": decision.test_plan},
            {"step": "writer", "model": settings.writer_model if uses_model and "writer" in settings.stages else None,
             "error": written_error, "removed_by_validation": removed},
        ],
        "status": "REVIEW" if review else "OK",
        "review_reasons": review,
        "output_row_sha256": hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest(),
    }
