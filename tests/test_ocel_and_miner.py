import json
import re
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from src.grounded_process_miner.miner import (
    compute_dfg, detect_rework_and_errors, extract_variants, mine_ocel_log,
)
from src.grounded_process_miner.ocel import (
    BOOK_PIPELINE_STEPS, QUESTION_REVIEW_STEPS, OcelAttribute, OcelEvent, OcelEventType,
    OcelLog, OcelObject, OcelObjectType, OcelRelationship, dump_ocel_json, event_attr,
    format_event_record, load_ocel_json, validate_ocel_log,
)

LOGS = Path(__file__).resolve().parents[1] / "examples" / "logs"


@pytest.mark.parametrize("domain", ["book-pipeline", "question-review"])
def test_sample_round_trip_and_candidate_evidence(domain, tmp_path):
    log = load_ocel_json(LOGS / f"{domain}-synthetic.ocel.json")
    assert not validate_ocel_log(log)
    assert log.domain == domain.replace("-", "_")
    assert log.tenant_id == f"tenant-{domain}-syn"
    dumped = tmp_path / "round-trip.ocel.json"
    dump_ocel_json(log, dumped)
    raw = json.loads(dumped.read_text(encoding="utf-8"))
    assert set(raw) == {"objectTypes", "eventTypes", "objects", "events", "x-grounded-domain", "x-grounded-tenant"}
    assert "objectId" in raw["events"][0]["relationships"][0]
    assert load_ocel_json(dumped) == log
    report = mine_ocel_log(log)
    reversed_log = replace(log, events=log.events[::-1], objects=log.objects[::-1])
    assert mine_ocel_log(reversed_log) == report
    assert report.dfg == compute_dfg(log)
    assert report.variants == extract_variants(log)
    assert report.rework_patterns == detect_rework_and_errors(log)
    assert {candidate.kind for candidate in report.candidates} == {"procedure", "error"}
    assert len({c.candidate_id for c in report.candidates}) == len(report.candidates)
    assert report.summary_dict()["candidate_count"] == len(report.candidates)
    json.dumps(report.summary_dict())
    events = {event.id: event for event in log.events}
    for candidate in report.candidates:
        assert re.fullmatch(rf"(?:proc|err)-{domain}-[0-9]{{2,}}", candidate.candidate_id)
        assert candidate.support_count >= 2
        assert isinstance(candidate.initial_strength, Decimal)
        assert Decimal("0.40") <= candidate.initial_strength <= Decimal("0.75")
        assert candidate.initial_strength.as_tuple().exponent == -2
        assert candidate.evidence_event_ids
        assert set(candidate.evidence_quotes) == set(candidate.evidence_event_ids)
        for eid in candidate.evidence_event_ids:
            quote = candidate.evidence_quotes[eid]
            assert quote and quote in format_event_record(events[eid])


def test_book_counts_variants_and_rework():
    log = load_ocel_json(LOGS / "book-pipeline-synthetic.ocel.json")
    assert [obj.id for obj in log.objects] == [f"book-syn-{i:02}" for i in range(1, 4)]
    result = compute_dfg(log)
    assert result.activity_counts == {step: 5 if step in {"editing", "blind_solve", "build", "checks"} else 3
                                      for step in BOOK_PIPELINE_STEPS}
    assert result.dfg_counts["editing", "blind_solve"] == 5
    assert result.dfg_counts["checks", "build"] == 2
    assert result.by_object_type == {"book": result.dfg_counts}
    variants = extract_variants(log, primary_object_types=("book",))
    assert [variant.count for variant in variants] == [2, 1]
    assert variants[1].sequence == BOOK_PIPELINE_STEPS
    assert variants[0].object_ids == ["book-syn-01", "book-syn-02"]
    assert set(variants[0].sequence) == set(BOOK_PIPELINE_STEPS)
    assert not extract_variants(log, primary_object_types=("question",))
    patterns = detect_rework_and_errors(log)
    for sequence, code in [
        (("blind_solve", "editing", "blind_solve"), "answer_mismatch"),
        (("checks", "build", "checks"), "margin_violation"),
    ]:
        hit = next(pattern for pattern in patterns if pattern.activities == sequence)
        assert (hit.pattern_kind, hit.count, hit.error_codes) == ("rework_cycle", 2, [code])
        assert len(hit.event_ids) == 6
    assert any(p.pattern_kind == "repeated_error" and p.count == 2 and p.error_codes == ["margin_violation"]
               for p in patterns)


def test_question_counts_and_support_thresholds():
    log = load_ocel_json(LOGS / "question-review-synthetic.ocel.json")
    assert [obj.id for obj in log.objects] == [f"q-syn-{i:02}" for i in range(1, 6)]
    report = mine_ocel_log(log, min_procedure_support=3, min_error_support=3)
    assert report.dfg.activity_counts == {"draft": 5, "blind_solve": 8, "mismatch": 3, "revision": 3}
    assert report.dfg.dfg_counts == {("draft", "blind_solve"): 5, ("blind_solve", "mismatch"): 3,
                                     ("mismatch", "revision"): 3, ("revision", "blind_solve"): 3}
    assert report.variants[0].sequence == QUESTION_REVIEW_STEPS + ("blind_solve",)
    assert report.variants[0].count == 3
    cycle = next(p for p in report.rework_patterns if p.pattern_kind == "rework_cycle")
    assert cycle.activities == ("blind_solve", "mismatch", "revision", "blind_solve")
    assert cycle.count == 3
    assert cycle.error_codes == ["ambiguous_stem", "distractor_overlap"]
    assert all(candidate.support_count >= 3 for candidate in report.candidates)
    assert any(candidate.kind == "error" for candidate in report.candidates)
    assert not mine_ocel_log(log, min_procedure_support=99, min_error_support=99).candidates


def test_validation_rejects_bad_references_fields_and_ids():
    log = OcelLog(
        [OcelObjectType("book", [])], [OcelEventType("plan", [])],
        [OcelObject("book-syn-01", "book"), OcelObject("book-syn-01", "unknown")],
        [OcelEvent("evt-syn-01", "plan", "2026-02-29T00:00:00Z"),
         OcelEvent("evt-syn-01", "unknown", "2026-01-01T00:00:00+00:99",
                   [OcelAttribute("", 0)], [OcelRelationship("book-syn-02", "subject")]),
         OcelEvent("", "plan", "2026-01-01")],
    )
    errors = validate_ocel_log(log)
    for text in ("Duplicate object ID", "Duplicate event ID", "object type", "event type", "attribute name",
                 "relationship objectId", "invalid event ID"):
        assert any(text in error for error in errors)
    assert sum("ISO-8601" in error for error in errors) == 3


def test_object_attribute_json_uses_initial_time(tmp_path):
    log = OcelLog([OcelObjectType("book", [{"name": "count", "type": "integer"}])], [],
                  [OcelObject("book-syn-01", "book", [OcelAttribute("count", 2)])], [])
    path = tmp_path / "object.ocel.json"
    dump_ocel_json(log, path)
    attr = json.loads(path.read_text(encoding="utf-8"))["objects"][0]["attributes"][0]
    assert attr == {"name": "count", "value": 2, "time": "1970-01-01T00:00:00Z"}
    assert load_ocel_json(path) == log


def test_timestamp_ties_offsets_precision_and_shared_events():
    links = [OcelRelationship("book-syn-01", "subject"), OcelRelationship("q-syn-01", "subject"),
             OcelRelationship("book-syn-01", "context")]
    events = [
        OcelEvent("evt-syn-00", "build", "2026-01-01T00:00:00.0000002Z", relationships=links),
        OcelEvent("evt-syn-02", "plan", "2026-01-01T01:00:00.0000001+01:00", relationships=links),
        OcelEvent("evt-syn-01", "plan", "2025-12-31T19:00:00.0000001-0500", relationships=links),
        OcelEvent("evt-syn-03", "checks", "2026-01-01T00:01:00Z",
                  [OcelAttribute("status", "failed")], links),
        OcelEvent("evt-syn-04", "checks", "2026-01-01T00:02:00Z",
                  [OcelAttribute("status", "failed")], links),
    ]
    log = OcelLog([OcelObjectType(name, []) for name in ("book", "question")],
                  [OcelEventType(name, []) for name in BOOK_PIPELINE_STEPS],
                  [OcelObject("book-syn-01", "book"), OcelObject("q-syn-01", "question")], events)
    dfg = compute_dfg(log)
    assert dfg.activity_counts == {"plan": 2, "build": 1, "checks": 2}
    edges = {("plan", "plan"): 1, ("plan", "build"): 1, ("build", "checks"): 1, ("checks", "checks"): 1}
    assert dfg.by_object_type == {"book": edges, "question": edges}
    assert dfg.dfg_counts == {edge: count * 2 for edge, count in edges.items()}
    patterns = detect_rework_and_errors(log)
    assert any(p.pattern_kind == "self_loop" and p.count == 2 and p.activities == ("plan", "plan") for p in patterns)
    assert any(p.pattern_kind == "repeated_error" and p.count == 2 and not p.error_codes for p in patterns)
    assert all(variant.sequence == ("plan", "plan", "build", "checks", "checks") for variant in extract_variants(log))


def test_event_record_is_canonical_and_single_line():
    event = OcelEvent("evt-syn-01", "checks", "2026-01-01T00:00:00Z",
                      [OcelAttribute("status", "failed"), OcelAttribute("count", 2)],
                      [OcelRelationship("q-syn-01", "context"), OcelRelationship("book-syn-01", "subject")])
    expected = "[evt-syn-01] time=2026-01-01T00:00:00Z step=checks objects=book-syn-01,q-syn-01 attrs=count=2,status=failed"
    assert format_event_record(event) == expected
    assert format_event_record(replace(event, attributes=event.attributes[::-1], relationships=event.relationships[::-1])) == expected
    assert event_attr(event, "count") == 2
    assert event_attr(event, "absent", "default") == "default"
    escaped = replace(event, attributes=[OcelAttribute("status", "failed\nretry\u2028")])
    assert format_event_record(escaped).splitlines() == [format_event_record(escaped)]
