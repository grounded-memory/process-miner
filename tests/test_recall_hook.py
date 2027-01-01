import json

import pytest

from src.grounded_process_miner import RECALL_EVENT_TYPES, RecallOcelRecorder, emit_recall_ocel_event
from src.grounded_process_miner.miner import extract_variants, mine_ocel_log
from src.grounded_process_miner.ocel import load_ocel_json, validate_ocel_log
from src.grounded_process_miner.privacy import audit_ocel_log

TENANT = "tenant-recall-syn"
BASE = {"source_id": "src-1", "revision_hash": "sha256:abc"}
SEQUENCE = ("recall_triggered", "engram_recalled", "engram_reverified")
TIME = "2026-01-01T00:00:00Z"


def emit(event_type="engram_recalled", **overrides):
    return emit_recall_ocel_event(event_type, **{"tenant_id": TENANT, "engram_ids": ["eng-1"], **BASE, **overrides})


def test_supported_event_types():
    assert RECALL_EVENT_TYPES == (*SEQUENCE, "engram_rejected_after_recall")


@pytest.mark.parametrize("event_type", RECALL_EVENT_TYPES)
def test_emits_valid_ocel_structure(event_type):
    emitted = emit(event_type, engram_ids=["eng-1", "eng-2", "eng-1"], recall_id="rec-1",
                   reason="source revised", timestamp=TIME, metadata={"attempt": 2, "automatic": True})
    event, objects = emitted["event"], emitted["objects"]
    assert set(event) == {"id", "type", "time", "attributes", "relationships"}
    assert (event["type"], event["time"]) == (event_type, TIME)
    assert {attr["name"]: attr["value"] for attr in event["attributes"]} == {
        "tenant_id": TENANT, **BASE, "recall_id": "rec-1", "reason": "source revised",
        "attempt": 2, "automatic": True,
    }
    assert [(obj["id"], obj["type"]) for obj in objects] == [
        ("source:src-1", "source"), ("recall:rec-1", "recall"),
        ("engram:eng-1", "engram"), ("engram:eng-2", "engram"),
    ]
    assert event["relationships"] == [{"objectId": obj["id"], "qualifier": obj["type"]} for obj in objects]
    for obj in objects:
        assert all(set(attr) == {"name", "value", "time"} for attr in obj["attributes"])
        assert {attr["name"]: attr["value"] for attr in obj["attributes"]}["tenant_id"] == TENANT

    recorder = RecallOcelRecorder(TENANT)
    recorder.add(emitted)
    assert validate_ocel_log(recorder.to_log()) == []
    declared = {row["name"]: {attr["name"]: attr["type"] for attr in row["attributes"]}
                for row in recorder.to_ocel_dict()["eventTypes"]}
    assert declared[event_type]["attempt"] == "integer"
    assert declared[event_type]["automatic"] == "boolean"


def test_default_recall_id_groups_by_tenant_source_and_revision():
    def recall(**overrides):
        return emit(**overrides)["objects"][1]["id"]

    assert recall() == recall(event_type="engram_reverified")
    assert len({recall(), recall(tenant_id="other"), recall(source_id="src-2"), recall(revision_hash="x")}) == 4


@pytest.mark.parametrize("overrides", [
    {"event_type": "unknown"}, {"tenant_id": " "}, {"source_id": ""}, {"revision_hash": ""},
    {"recall_id": ""}, {"engram_ids": "eng-1"}, {"engram_ids": [""]}, {"engram_ids": []},
    {"timestamp": "yesterday"}, {"metadata": {"tenant_id": "other"}}, {"metadata": {"nested": {}}},
    {"metadata": {"score": float("nan")}},
])
def test_rejects_invalid_input(overrides):
    with pytest.raises(ValueError):
        emit(**overrides)


def test_trigger_may_precede_engram_discovery():
    assert [obj["type"] for obj in emit("recall_triggered", engram_ids=[])["objects"]] == ["source", "recall"]


def test_round_trip_mines_recall_sequence(tmp_path):
    recorder = RecallOcelRecorder(TENANT)
    # Equal timestamps check that recording order breaks ties.
    for event_type in SEQUENCE:
        recorder.record(event_type, **BASE, engram_ids=["eng-1", "eng-2"], timestamp=TIME)
    path = tmp_path / "recall.ocel.json"
    recorder.write_json(path)
    assert json.loads(path.read_text(encoding="utf-8")) == recorder.to_ocel_dict()

    log = load_ocel_json(path)
    assert log == recorder.to_log()
    assert (log.domain, log.tenant_id) == ("recall_memory", TENANT)
    assert validate_ocel_log(log) == []
    assert audit_ocel_log(log).passed
    report = mine_ocel_log(log)
    variants = {variant.object_type: variant for variant in report.variants}
    assert set(variants) == {"source", "recall", "engram"}
    assert all(variant.sequence == SEQUENCE for variant in variants.values())
    assert variants["engram"].object_ids == ["engram:eng-1", "engram:eng-2"]
    assert report.dfg.by_object_type["engram"] == {SEQUENCE[:2]: 2, SEQUENCE[1:]: 2}
    assert report.rework_patterns == []
    assert any(c.title == f"engram procedure: {' -> '.join(SEQUENCE)}" for c in report.candidates)


def test_repeated_recall_is_mined_as_rework():
    recorder = RecallOcelRecorder(TENANT)
    for revision, outcome in (("rev-1", "engram_reverified"), ("rev-2", "engram_rejected_after_recall")):
        for event_type in (*SEQUENCE[:2], outcome):
            recorder.record(event_type, source_id="src-1", revision_hash=revision, engram_ids=["eng-1"])
    log = recorder.to_log()
    assert {v.sequence for v in extract_variants(log, primary_object_types=("recall",))} == {
        SEQUENCE, (*SEQUENCE[:2], "engram_rejected_after_recall"),
    }
    cycles = [p for p in mine_ocel_log(log).rework_patterns if p.pattern_kind == "rework_cycle"]
    cycle = next(p for p in cycles if p.activities == (*SEQUENCE, "recall_triggered"))
    assert "engram:eng-1" in cycle.object_ids


def test_recorder_rejects_bad_events_without_changing_state():
    recorder = RecallOcelRecorder(TENANT)
    emitted = recorder.record("engram_recalled", **BASE, engram_ids=["eng-1"], metadata={"attempt": 1})
    before = recorder.to_ocel_dict()
    for bad in (emitted, emit(tenant_id="other"), emit(engram_ids=["eng-9"], metadata={"new": 1, "attempt": "two"})):
        with pytest.raises(ValueError):
            recorder.add(bad)
    emitted["event"]["type"] = "mutated"
    recorder.to_ocel_dict()["events"].clear()
    assert recorder.to_ocel_dict() == before
