import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
LOG = EXAMPLES / "logs" / "question-review-synthetic.ocel.json"
FEEDBACK = EXAMPLES / "feedback" / "sample-feedback.json"


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "grounded_process_miner", *map(str, args)],
                          cwd=ROOT, text=True, capture_output=True, check=False)


def test_mine_and_verify_cli(tmp_path):
    out = tmp_path / "out.ttl"
    audit = tmp_path / "audit.json"
    mined = run_cli("mine", LOG, "--out", out, "--audit-out", audit, "--feedback", FEEDBACK, "--promote-candidates")
    assert mined.returncode == 0, (mined.stdout, mined.stderr)
    assert out.stat().st_size > 0
    assert json.loads(audit.read_text())["passed"] is True
    verified = run_cli("verify", out)
    assert verified.returncode == 0, (verified.stdout, verified.stderr)
    result = json.loads(verified.stdout)
    assert result["conforms"] is True
    assert result["files"][0]["engram_count"] > 0
    assert result["files"][0]["applied_feedback_count"] == 3
    assert result["files"][0]["untrusted_applied_violations"] == 0

    broken = tmp_path / "broken.ttl"
    broken.write_text("not valid Turtle", encoding="utf-8")
    verified = run_cli("verify", broken, out)
    assert verified.returncode != 0
    result = json.loads(verified.stdout)
    assert result["conforms"] is False
    assert [entry["conforms"] for entry in result["files"]] == [False, True]


def test_audit_privacy_cli_blocks_private_fields_and_mining(tmp_path):
    audit = tmp_path / "audit.json"
    checked = run_cli("audit-privacy", LOG, "--out", audit)
    assert checked.returncode == 0, (checked.stdout, checked.stderr)
    result = json.loads(audit.read_text())
    assert result["passed"] and result["files"][0]["external_calls"] == 0

    bad_log = tmp_path / "bad.ocel.json"
    data = json.loads(LOG.read_text())
    data["events"][0]["private_notes"] = "synthetic secret marker"
    bad_log.write_text(json.dumps(data), encoding="utf-8")
    checked = run_cli("audit-privacy", LOG, bad_log)
    assert checked.returncode != 0
    result = json.loads(checked.stdout)
    assert result["passed"] is False
    assert [entry["passed"] for entry in result["files"]] == [True, False]
    assert "synthetic secret marker" not in checked.stdout

    out = tmp_path / "blocked.ttl"
    mined = run_cli("mine", bad_log, "--out", out, "--audit-out", audit)
    assert mined.returncode != 0
    assert not out.exists()
    assert json.loads(audit.read_text())["passed"] is False


def test_run_samples_cli(tmp_path):
    run = run_cli("run-samples", "--out-dir", tmp_path)
    assert run.returncode == 0, (run.stdout, run.stderr)
    assert json.loads(run.stdout)["conforms"] is True
    for name in ("book-pipeline", "question-review"):
        assert (tmp_path / f"{name}.ttl").is_file()
        assert json.loads((tmp_path / f"{name}.privacy.json").read_text())["passed"] is True
