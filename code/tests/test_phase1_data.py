"""Phase 1: loader, time rules, walking skeleton, evaluator invariants."""

import copy
import csv
import json

from agent.compiler.spec import EMPTY_SPEC
from agent.data.loader import build_pack, resolve_limit_states
from agent.engine.plan import decide as plan_decide
from agent.output.csv_writer import write_output
from agent.output.render import output_row
from contracts.output import OUTPUT_HEADER
from evaluator.contract import row_problems
from evaluator.invariants import check_case
from evaluator.ledgers import check_claims
from evaluator.raw import RawData, requests_by_case
from runtime import paths


def decide(pack, rules, spec=EMPTY_SPEC):
    decision = plan_decide(pack, spec, rules)
    return output_row(pack, decision), decision.rules_fired


def test_dataset_integrity(repo):
    assert repo.integrity_problems() == []


def test_an_evidence_pack_is_built_for_every_scored_request(repo, scored):
    assert len(scored) == 500
    packs = [build_pack(repo, request) for request in scored.values()]
    assert all(p.scopes and p.deliveries for p in packs)
    assert all(p.brief_path for p in packs)


def test_active_limit_is_the_signed_row_not_the_superseded_or_future_one(pack_of):
    states = {lim.limit_id: lim.state for lim in pack_of("case_126").ad_limits}
    assert states["ad-limit_807"] == "current" and states["ad-limit_808"] == "current"
    assert states["ad-limit_803"] == "superseded" and states["ad-limit_804"] == "not_yet_reported"


def test_a_newer_signed_limit_can_raise_an_earlier_cap(pack_of):
    current = [lim for lim in pack_of("case_100").ad_limits if lim.state == "current" and lim.ad_id == "ad_127"]
    assert [float(lim.max_spend_usd) for lim in current] == [95.0]


def test_limit_known_but_not_yet_effective_is_not_in_force(pack_of, rules):
    pack = pack_of("case_62")
    assert {lim.limit_id: lim.state for lim in pack.ad_limits}["ad-limit_139"] == "future_known"
    row, fired = decide(pack, rules)
    assert row["allocations_json"] == [{"ad_variant_id": "ad_136", "scope": {"scope_id": "scope_675"},
                                        "allocation_usd": 62}]
    assert row["unallocated_budget_usd"] == 63 and "R2" in fired


def test_limit_states_cover_every_version():
    rows = [{"limit_id": "ad-limit_1", "effective_on": "2026-01-01", "reported_on": "2026-01-01"},
            {"limit_id": "ad-limit_2", "effective_on": "2026-01-05", "reported_on": "2026-01-05"},
            {"limit_id": "ad-limit_3", "effective_on": "2026-01-20", "reported_on": "2026-01-06"},
            {"limit_id": "ad-limit_4", "effective_on": "2026-01-09", "reported_on": "2026-01-09"}]
    from datetime import date
    assert resolve_limit_states(rows, date(2026, 1, 7)) == {
        "ad-limit_1": "superseded", "ad-limit_2": "current",
        "ad-limit_3": "future_known", "ad-limit_4": "not_yet_reported"}


def test_cutoff_day_is_included(pack_of, sample_answers):
    pack = pack_of("case_32")
    on_cutoff = [r.report_id for r in pack.secondary_reports if r.reported_on == pack.request.as_of]
    assert on_cutoff and all(r.visible for r in pack.secondary_reports if r.report_id in on_cutoff)
    cited = {ref["source_id"] for ref in sample_answers["case_32"]["evidence_refs_json"]}
    assert cited & set(on_cutoff)  # the worked sample itself uses a record reported on as_of


def test_records_after_the_cutoff_are_marked_not_visible(pack_of):
    pack = pack_of("case_01")
    late = [r for r in pack.secondary_reports if r.reported_on > pack.request.as_of]
    assert late and not any(r.visible for r in late)


def test_named_delivery_and_peer_paths_are_used(pack_of):
    assert "named_id" in {d.retrieved_by for d in pack_of("case_106").deliveries}
    assert "peer_campaign" in {d.retrieved_by for d in pack_of("case_01").deliveries}


def test_duplicate_reports_do_not_change_spend(pack_of, rules):
    pack = pack_of("case_38")
    row, _ = decide(pack, rules)
    doubled = pack.model_copy(update={"outcome_reports": pack.outcome_reports * 2,
                                      "secondary_reports": pack.secondary_reports * 2})
    again, _ = decide(doubled, rules)
    assert again["allocations_json"] == row["allocations_json"]
    assert [m["spend_usd"] for m in again["decision_metrics_json"]] == [m["spend_usd"] for m in row["decision_metrics_json"]]


def test_empty_scope_cap_means_no_cap(pack_of, rules):
    row, fired = decide(pack_of("case_38"), rules)
    assert row["allocations_json"][0]["allocation_usd"] == 145 and row["unallocated_budget_usd"] == 0
    assert "R1" in fired


def test_all_sample_allocations_and_metrics_match(repo, samples, sample_answers, rules):
    def key(a):
        return (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
    mismatched_values = 0
    for case_id, request in samples.items():
        row, _ = decide(build_pack(repo, request), rules)
        expected = sample_answers[case_id]
        assert sorted(map(key, row["allocations_json"])) == sorted(map(key, expected["allocations_json"])), case_id
        assert float(row["unallocated_budget_usd"]) == float(expected["unallocated_budget_usd"]), case_id
        want = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in expected["decision_metrics_json"]}
        got = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in row["decision_metrics_json"]}
        assert set(want) == set(got), case_id
        for k in want:
            for part, fields in (("primary", ("value", "status")), ("secondary", ("value", "status", "meets_limit"))):
                mismatched_values += sum(want[k][part][f] != got[k][part][f] for f in fields)
    assert mismatched_values == 0


def test_output_file_format(tmp_path, repo, scored, rules):
    rows = [decide(build_pack(repo, request), rules)[0] for request in list(scored.values())[:25]]
    path = tmp_path / "output.csv"
    write_output(rows, path)
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.decode("utf-8")
    with path.open(encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert list(parsed[0]) == OUTPUT_HEADER and len(parsed) == 25
    cell = parsed[0]["decision_metrics_json"]
    assert "\n" not in cell and json.dumps(json.loads(cell), ensure_ascii=False, separators=(",", ":")) == cell


def _checked(case_id, row):
    request = {**requests_by_case(paths.DATASET_DIR / "marketing_requests.csv")}[case_id]
    flat = {k: (json.dumps(v, separators=(",", ":")) if k.endswith("_json") else str(v)) for k, v in row.items()}
    raw = RawData(paths.DATASET_DIR)
    verdict = check_case(request, flat, raw)
    if verdict.parsed is not None:  # same order as evaluation/main.py; no trace: nothing is declared
        verdict.failed += row_problems(flat, verdict.parsed)
        check_claims(request, flat, verdict.parsed, raw, None, verdict)
    return verdict


def test_evaluator_passes_a_valid_plan_and_catches_seeded_faults(pack_of, rules):
    row, _ = decide(pack_of("case_62"), rules)
    assert _checked("case_62", row).verdict == "PASS"

    overspend = copy.deepcopy(row)
    overspend["allocations_json"][0]["allocation_usd"] = 100  # limit in effect is 62 USD
    overspend["unallocated_budget_usd"] = 25
    assert any("exceeds the limit" in f for f in _checked("case_62", overspend).failed)

    future_limit = copy.deepcopy(row)  # spends against the limit that takes effect after the deadline
    future_limit["allocations_json"].append({"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_674"},
                                             "allocation_usd": 20})
    future_limit["unallocated_budget_usd"] = 43
    assert any("exceeds the limit" in f for f in _checked("case_62", future_limit).failed)

    unbalanced = copy.deepcopy(row)
    unbalanced["unallocated_budget_usd"] = 0
    assert any("reconcile" in f for f in _checked("case_62", unbalanced).failed)

    late_citation = copy.deepcopy(row)
    raw = RawData(paths.DATASET_DIR)
    late_id = next(i for i, reported in raw.report_dates.items() if reported > "2026-10-07")  # after as_of
    late_citation["evidence_refs_json"].append({"source_id": late_id, "detail": "reported after the cutoff"})
    assert any("after the cutoff" in f for f in _checked("case_62", late_citation).failed)

    ineligible = copy.deepcopy(decide(pack_of("case_38"), rules)[0])
    ineligible["allocations_json"][0]["scope"]["scope_id"] = "scope_330"
    assert any("not eligible" in f for f in _checked("case_38", ineligible).failed)
