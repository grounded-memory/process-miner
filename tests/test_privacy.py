import json
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.grounded_process_miner.ocel import (
    OcelAttribute, event_attr, load_ocel_json, validate_ocel_log,
)
from src.grounded_process_miner.privacy import (
    FORBIDDEN_FIELD_NAMES, FORBIDDEN_PATH_PATTERNS, LocalLogAdapter,
    audit_ocel_log, sanitize_record,
)

LOGS = Path(__file__).resolve().parents[1] / "examples" / "logs"


@pytest.fixture
def local_input_dir(tmp_path):
    # On macOS the system temp directory can resolve under a blocked prefix.
    if any(pattern in tmp_path.resolve().as_posix().casefold() for pattern in FORBIDDEN_PATH_PATTERNS):
        with tempfile.TemporaryDirectory(dir=Path.home()) as directory:
            yield Path(directory)
    else:
        yield tmp_path


def test_sanitize_record_strips_all_forbidden_fields_and_paths():
    bad_fields = dict.fromkeys(FORBIDDEN_FIELD_NAMES, "synthetic-marker")
    bad_values = [f"synthetic:{pattern}/syn-01" for pattern in FORBIDDEN_PATH_PATTERNS]
    original = {
        "step": "plan", "nested": [bad_fields, {"name": "raw_prompt", "value": "synthetic-marker"}],
        "locations": bad_values, "status": "passed",
    }
    cleaned, fields, paths = sanitize_record(original)
    assert fields == len(FORBIDDEN_FIELD_NAMES) + 1
    assert paths == len(FORBIDDEN_PATH_PATTERNS)
    assert cleaned == {"step": "plan", "nested": [{}], "locations": ["[redacted]"] * paths, "status": "passed"}
    assert original["locations"] == bad_values and set(bad_fields) == FORBIDDEN_FIELD_NAMES


def test_local_adapter_sanitizes_jsonl_and_reports_counts(local_input_dir):
    lines = [
        {"event_id": "evt-syn-01", "step": "plan", "timestamp": "2026-01-01T00:00:00Z",
         "book_id": "book-syn-01", "private_notes": "synthetic-marker",
         "attributes": {"count": 2, "path": f"syn/{FORBIDDEN_PATH_PATTERNS[-1]}syn-01"}},
        {"id": "evt-syn-02", "type": "checks", "time": "2026-01-01T00:01:00Z", "status": "failed",
         "relationships": [{"objectId": "book-syn-01", "qualifier": "subject"}],
         "attributes": [{"name": "source_text", "value": "synthetic-marker"},
                        {"name": "location", "value": f"syn/{FORBIDDEN_PATH_PATTERNS[-2]}"},
                        {"name": "error_code", "value": "margin_violation"}]},
    ]
    path = local_input_dir / "synthetic.jsonl"
    path.write_text("\n\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    log, report = LocalLogAdapter().load_jsonl_to_ocel(path)
    assert not validate_ocel_log(log)
    assert (log.domain, log.tenant_id) == ("book_pipeline", "tenant-local")
    assert [obj.id for obj in log.objects] == ["book-syn-01"]
    assert [(event.id, event.type) for event in log.events] == [("evt-syn-01", "plan"), ("evt-syn-02", "checks")]
    assert event_attr(log.events[0], "count") == 2
    assert event_attr(log.events[0], "path") == "[redacted]"
    assert event_attr(log.events[1], "location") == "[redacted]"
    assert event_attr(log.events[1], "status") == "failed"
    assert event_attr(log.events[1], "error_code") == "margin_violation"
    assert report.local_only and report.passed and not report.violations
    assert report.external_calls == 0 and report.records_scanned == 3
    assert (report.fields_stripped, report.paths_blocked) == (2, 2)
    assert report.to_dict()["checked_source"] == path.name
    assert datetime.fromisoformat(report.to_dict()["timestamp"]).utcoffset().total_seconds() == 0


def test_local_adapter_blocks_filename_and_resolved_alias(local_input_dir):
    blocked = local_input_dir / f"synthetic{FORBIDDEN_PATH_PATTERNS[-2]}.jsonl"
    blocked.write_text("not-json\n", encoding="utf-8")
    alias = local_input_dir / "synthetic-alias.jsonl"
    alias.symlink_to(blocked)
    for path in (blocked, alias):
        log, report = LocalLogAdapter().load_jsonl_to_ocel(path)
        assert not log.events
        assert report.local_only and not report.passed and report.paths_blocked == 1
        assert report.external_calls == report.records_scanned == 0
        assert "input file: blocked path" in report.violations
        assert blocked.name not in json.dumps(report.to_dict())


@pytest.mark.parametrize("sample", ["book-pipeline", "question-review"])
def test_audit_passes_for_synthetic_samples(sample):
    log = load_ocel_json(LOGS / f"{sample}-synthetic.ocel.json")
    report = audit_ocel_log(log, source_label="synthetic-example")
    assert report.local_only and report.passed and not report.violations
    assert report.external_calls == report.fields_stripped == report.paths_blocked == 0
    assert report.records_scanned == len(log.objects) + len(log.events)
    assert report.checked_source == "synthetic-example"


def test_audit_fails_on_dirty_log_without_echoing_values():
    log = load_ocel_json(LOGS / "book-pipeline-synthetic.ocel.json")
    blocked = f"syn/{FORBIDDEN_PATH_PATTERNS[-1]}syn-01"
    log.objects[0].attributes.append(OcelAttribute("raw_draft", "synthetic-marker"))
    log.events[0].attributes.append(OcelAttribute("location", blocked))
    report = audit_ocel_log(log, source_label=blocked)
    assert not report.passed
    assert {violation.split(":", 1)[0] for violation in report.violations} == {"object 1", "event 1", "source label"}
    assert event_attr(log.events[0], "location") == blocked
    payload = json.dumps(report.to_dict())
    assert blocked not in payload and "synthetic-marker" not in payload
