"""Builds the evidence card: the text the compiler model is allowed to read for one case.

Only records visible at as_of are shown, and only the limit version in effect carries its
reason text. Superseded and future limit versions are listed without text, so they cannot
introduce a condition (they are context for "what would change the plan" only). Media file
names are not shown: a file name is not evidence of what the creative contains.
"""

from agent.model import EvidencePack


def _media_kind(path: str | None) -> str:
    if not path:
        return "none"
    files = [p for p in path.splitlines() if p.strip()]
    kind = "video" if files[0].lower().endswith(".mp4") else "image"
    return f"{kind} x{len(files)}" if len(files) > 1 else kind


def build_card(pack: EvidencePack) -> tuple[str, dict[str, str]]:
    """Returns the card text and a map source_id -> quotable text (used later for grounding)."""
    req = pack.request
    sources: dict[str, str] = {req.case_id: req.question}
    lines = [
        f"CASE {req.case_id}  campaign {req.campaign_id}  as_of {req.as_of}  decision_deadline {req.decision_deadline}",
        f"budget_usd {req.budget_usd}  objective {req.objective}  success_event {req.success_event}",
        f"outcome_value_usd {req.outcome_value_usd}  incentive_cost_usd {req.incentive_cost_usd}",
        f"secondary limit: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        "", f"QUESTION (source_id {req.case_id}):", req.question, "", "SCOPES"]
    for s in pack.scopes:
        owner = "case" if s.case_id == req.case_id else "peer/other"
        lines.append(f"{s.scope_id} | {owner} | eligible={s.eligible} | cap={s.max_spend_usd} | {s.country} {s.region} | "
                     f"{s.platform} {s.channel} | {s.device} {s.os} | lang {s.language} | age {s.age_band} | {s.audience}")
    lines.append("\nADS")
    for a in pack.ads:
        lines.append(f"{a.ad_id} | {a.ad_source} | {a.brand} | cta={a.cta} | media={_media_kind(a.media_path)} | copy: {a.ad_copy}")
    lines.append("\nDELIVERIES")
    for d in pack.deliveries:
        lines.append(f"{d.delivery_id} | {d.scope_id} | {d.ad_id} | spend {d.spend_usd} | {d.delivery_date} | via {d.retrieved_by}")
    lines.append("\nOUTCOME REPORTS (visible at as_of)")
    for r in sorted((r for r in pack.outcome_reports if r.visible), key=lambda r: (r.delivery_id, r.reported_on)):
        lines.append(f"{r.report_id} | {r.delivery_id} | {r.stage} | {r.event} | count={r.count} | reported {r.reported_on}"
                     f" | settles {r.settles_on} | definition: {r.measurement_definition}")
        if r.measurement_definition:
            sources[r.report_id] = r.measurement_definition
    lines.append("\nSECONDARY REPORTS (visible at as_of)")
    for r in sorted((r for r in pack.secondary_reports if r.visible), key=lambda r: (r.delivery_id, r.reported_on)):
        lines.append(f"{r.report_id} | {r.delivery_id} | {r.metric} | {r.numerator}/{r.denominator} | "
                     f"window {r.window_days}d | reported {r.reported_on} | settles {r.settles_on}")
    lines.append("\nAD LIMITS")
    for lim in pack.ad_limits:
        if lim.state == "not_yet_reported":
            continue
        text = f"reason: {lim.reason}" if lim.state == "current" else "(reason text withheld: not the version in effect)"
        lines.append(f"{lim.limit_id} | {lim.scope_id} | {lim.ad_id} | max {lim.max_spend_usd} | capacity "
                     f"{lim.remaining_capacity} | reported {lim.reported_on} | effective {lim.effective_on} | "
                     f"{lim.state.upper()} | {text}")
        if lim.state == "current" and lim.reason:
            sources[lim.limit_id] = lim.reason
    visible_ab = [r for r in pack.ab_rows if r.visible]
    if visible_ab:
        lines.append("\nA/B TEST ROWS (visible at as_of)")
        for r in visible_ab:
            lines.append(f"{r.comparison_id} | {r.arm_id} | {r.delivery_id} | assignment: {r.assignment_method} | "
                         f"changed: {r.changed_element} | held fixed: {r.held_fixed}")
            key = f"{r.comparison_id}/{r.arm_id}/{r.delivery_id}"
            sources[key] = " ".join(filter(None, [r.assignment_method, r.changed_element, r.held_fixed]))
    if pack.video_segments:
        lines.append("\nVIDEO SEGMENTS PLAYED (ms from the start of the original video)")
        for seg in pack.video_segments:
            extra = seg.model_extra or {}
            lines.append(f"{seg.delivery_id} | {extra.get('segment_start_ms')}-{extra.get('segment_end_ms')}")
    return "\n".join(lines), sources
