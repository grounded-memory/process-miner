"""Command-line workflows for mining, verifying, and auditing local logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rdflib import Namespace
from rdflib.exceptions import ParserError

from .cause_classifier import apply_step_targeted_adjustments
from .feedback import apply_feedback_batch, load_feedback_json
from .gate_loop import apply_gates, load_turtle
from .miner import mine_ocel_log
from .ocel import load_ocel_json, validate_ocel_log
from .privacy import audit_ocel_log, sanitize_record
from .rdf_mapper import DEFAULT_BASE_IRI, map_mining_report_to_rdf
from .validate import validate_graph, validate_ttl_file

_INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, SyntaxError, ParserError)


def _blocked_path(path: Path) -> int:
    value = str(path)
    # macOS exposes these ordinary temporary directories through symlinks.
    if sys.platform == "darwin" and value.startswith(("/private/tmp/", "/private/var/folders/")):
        value = value.removeprefix("/private")
    return sanitize_record({"path": value})[2]


def _local_input(path: Path) -> Path:
    blocked = _blocked_path(path)
    if not blocked:
        path = path.resolve()
        blocked = _blocked_path(path)
    if blocked:
        raise ValueError("Input file: blocked path")
    return path


def _json_output(data: dict, path: Path | None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if path is None:
        print(text, end="")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _load_audited_log(path: Path):
    source = _local_input(path)
    log = load_ocel_json(source)
    report = audit_ocel_log(log, source_label=source.name)
    # The OCEL loader projects only modeled fields. Also inspect the original
    # document so a private field in an ignored extension cannot pass the audit.
    _, fields, paths = sanitize_record(json.loads(source.read_text(encoding="utf-8")))
    if fields or paths:
        report.passed = False
        report.violations.append("Original OCEL document contains a forbidden field or blocked path")
    return log, report


def _mine(ocel: Path, out: Path, audit_out: Path | None, feedback: Path | None, promote: bool) -> int:
    log, audit = _load_audited_log(ocel)
    if audit_out is not None:
        _json_output(audit.to_dict(), audit_out)
    if not audit.passed:
        print("Privacy audit failed; RDF was not written.", file=sys.stderr)
        return 1
    errors = validate_ocel_log(log)
    if errors:
        raise ValueError("Invalid OCEL log: " + "; ".join(errors))
    graph, tenant, engram_map = map_mining_report_to_rdf(log, mine_ocel_log(log), promote_candidates=promote)
    if feedback is not None:
        apply_feedback_batch(
            graph, load_feedback_json(_local_input(feedback)), engram_map=engram_map,
            tenant_uri=tenant, base_ns=Namespace(DEFAULT_BASE_IRI),
        )
    validation = validate_graph(graph)
    if not validation.conforms:
        _json_output(validation.to_dict(), None)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=str(out), format="turtle")
    return 0


def _verify(paths: list[Path]) -> int:
    reports = []
    for path in paths:
        try:
            report = validate_ttl_file(_local_input(path)).to_dict()
        except _INPUT_ERRORS as error:
            report = {"conforms": False, "errors": [str(error)]}
        reports.append({"file": path.name, **report})
    conforms = all(report["conforms"] for report in reports)
    _json_output({"conforms": conforms, "files": reports}, None)
    return 0 if conforms else 1


def _same_path(left: Path, right: Path) -> bool:
    return left.resolve() == right.resolve() or (left.exists() and right.exists() and left.samefile(right))


def _apply_gates_command(args: argparse.Namespace) -> int:
    memory = [_local_input(path) for path in args.memory]
    records = _local_input(args.records)
    if args.report is not None and _same_path(args.report, args.out):
        raise ValueError("--report and --out must be different files")
    destinations = [args.out] if args.apply else []
    if args.report is not None:
        destinations.append(args.report)
    if any(_same_path(dest, source) for dest in destinations for source in (*memory, records)):
        raise ValueError("Outputs must not overwrite input files")

    graph, report = apply_gates(load_turtle(memory), load_turtle([records]),
                                timestamp=args.timestamp, dry_run=not args.apply)
    _json_output(report, args.report)
    if not report["conforms"]:
        print("Gate-loop validation failed; RDF was not written.", file=sys.stderr)
        return 1
    if args.apply:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        graph.serialize(destination=str(args.out), format="turtle")
    return 0


def _classify_mismatches_command(args: argparse.Namespace) -> int:
    memory = [_local_input(path) for path in args.memory]
    source = _local_input(args.mismatches)
    if not args.dry_run and args.out is None:
        raise ValueError("--out is required unless --dry-run is set")
    if args.report is not None and args.out is not None and _same_path(args.report, args.out):
        raise ValueError("--report and --out must be different files")
    destinations = (args.report, None if args.dry_run else args.out)
    if any(_same_path(dest, path) for dest in destinations if dest is not None for path in (*memory, source)):
        raise ValueError("Outputs must not overwrite input files")
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Expected a JSON list of mismatch objects")
    _, fields, paths = sanitize_record({"mismatches": records})
    if fields or paths:
        raise ValueError("Mismatch records contain forbidden fields or blocked paths")
    options = {"delta": args.delta} if args.delta is not None else {}
    graph, report = apply_step_targeted_adjustments(load_turtle(memory), records, timestamp=args.timestamp, **options)
    _json_output(dict(report, dry_run=args.dry_run), args.report)
    if not report["conforms"]:
        print("Mismatch validation failed; RDF was not written.", file=sys.stderr)
        return 1
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        graph.serialize(destination=str(args.out), format="turtle")
    return 0


def _audit(paths: list[Path], out: Path | None) -> int:
    reports = []
    for path in paths:
        try:
            _, report = _load_audited_log(path)
            result = report.to_dict()
        except _INPUT_ERRORS as error:
            result = {"passed": False, "violations": [str(error)]}
        reports.append({"file": path.name, **result})
    passed = all(report["passed"] for report in reports)
    _json_output({"passed": passed, "files": reports}, out)
    return 0 if passed else 1


def _run_samples(out_dir: Path) -> int:
    examples = Path(__file__).resolve().parents[2] / "examples"
    if not examples.is_dir():
        examples = Path.cwd() / "examples"
    feedback = examples / "feedback" / "sample-feedback.json"
    outputs = []
    failed = False
    for sample in ("book-pipeline", "question-review"):
        out = out_dir / f"{sample}.ttl"
        status = _mine(
            examples / "logs" / f"{sample}-synthetic.ocel.json",
            out, out_dir / f"{sample}.privacy.json", feedback, True,
        )
        if status:
            failed = True
        else:
            outputs.append(out)
    verify_status = _verify(outputs) if outputs else 1
    return 1 if failed else verify_status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mine = commands.add_parser("mine", help="Mine an OCEL JSON log to Engram Turtle")
    mine.add_argument("ocel_json", type=Path)
    mine.add_argument("--out", type=Path, required=True)
    mine.add_argument("--feedback", type=Path)
    mine.add_argument("--promote-candidates", action="store_true")
    mine.add_argument("--audit-out", type=Path)
    verify = commands.add_parser("verify", help="Verify one or more Turtle files")
    verify.add_argument("ttl_files", nargs="+", type=Path)
    audit = commands.add_parser("audit-privacy", help="Audit one or more OCEL JSON files")
    audit.add_argument("ocel_json_files", nargs="+", type=Path)
    audit.add_argument("--out", type=Path)
    samples = commands.add_parser("run-samples", help="Mine and verify both synthetic logs with feedback")
    samples.add_argument("--out-dir", type=Path, required=True)
    gates = commands.add_parser("apply-gates", help="Preview or apply reviewed evaluation gates")
    gates.add_argument("--memory", action="append", type=Path, required=True)
    gates.add_argument("--records", type=Path, required=True)
    gates.add_argument("--out", type=Path, required=True)
    gates.add_argument("--apply", action="store_true", help="Write validated Turtle (default: dry-run)")
    gates.add_argument("--report", type=Path, help="Write the JSON report here instead of stdout")
    gates.add_argument("--timestamp", help="Override the record activity time with an ISO date-time")
    classify = commands.add_parser("classify-mismatches", help="Classify reviewed blind-solve mismatches")
    classify.add_argument("--memory", action="append", type=Path, required=True)
    classify.add_argument("--mismatches", type=Path, required=True, help="JSON list of mismatch objects")
    classify.add_argument("--dry-run", action="store_true", help="Preview without writing Turtle")
    classify.add_argument("--out", type=Path, help="Write validated Turtle here unless dry-running")
    classify.add_argument("--report", type=Path, help="Write the JSON report here instead of stdout")
    classify.add_argument("--timestamp", help="ISO date-time for the audit; defaults to now (UTC)")
    classify.add_argument("--delta", help="Nonnegative strength penalty (default: 0.10)")

    args = parser.parse_args(argv)
    try:
        if args.command == "mine":
            return _mine(args.ocel_json, args.out, args.audit_out, args.feedback, args.promote_candidates)
        if args.command == "verify":
            return _verify(args.ttl_files)
        if args.command == "apply-gates":
            return _apply_gates_command(args)
        if args.command == "classify-mismatches":
            return _classify_mismatches_command(args)
        if args.command == "audit-privacy":
            return _audit(args.ocel_json_files, args.out)
        return _run_samples(args.out_dir)
    except _INPUT_ERRORS as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1
