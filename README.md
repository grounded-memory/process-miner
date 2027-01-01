# grounded-memory/process-miner

Stage 2 (learning layer) of the **grounded-memory** system: mines OCEL 2.0 agent work logs into evidence-grounded Engram procedural memories (`engram-ontology` v0.2.0) and applies trust-gated feedback reconsolidation while preserving prior states.

Part of the [grounded-memory](https://github.com/grounded-memory) project.

## What this repository does

1. **OCEL 2.0 event-log format (`ocel.py`)**
   - Loads, validates, and serializes OCEL 2.0 JSON logs (`objectTypes`, `eventTypes`, `objects`, `events`) with deterministic single-line canonical event records (`format_event_record`) so evidence quotes match verbatim.
   - Covers two workflows:
     - **Book-production pipeline**: `plan`, `sources`, `prompts`, `outsourcing_round`, `editing`, `blind_solve`, `build`, `checks`
     - **Question-writing & review rounds**: `draft`, `blind_solve`, `mismatch`, `revision`
2. **Pure-Python process mining (`miner.py`)**
   - Computes directly-follows graphs (DFG) overall and per object type, extracts trace variants, and detects rework cycles, self-loops, and repeated errors.
   - Emits `ProceduralMemoryCandidate` records (`repeated_procedure` and `error_avoidance`) with verbatim evidence quotes pointing back to the OCEL event records.
   - Implemented directly in Python stdlib — **does not depend on `pm4py` (AGPL-3.0)**.
3. **Engram RDF v0.2.0 mapping & SHACL validation (`rdf_mapper.py`, `validate.py`)**
   - Maps OCEL events to `eng:RawEvent` (`eng:immutable true`) and mined candidates to `eng:Engram` with `prov:wasDerivedFrom` and `eng:hasEvidenceSegment` (`eng:EvidenceSegment`, `oa:SpecificResource`, `oa:TextQuoteSelector`, `oa:TextPositionSelector`, `eng:line`, `eng:verificationStatus eng:verbatim`).
   - Validates outputs with `pyshacl` against the vendored unmodified `engram-ontology` v0.2.0 (`engram.ttl` + `engram.shacl.ttl`), plus Stage 2 invariants (100% evidence grounding, verbatim quote/offset match, preserved `eng:EngramVersion` for every applied feedback, zero applied untrusted feedback).
4. **Trust-gated feedback & reconsolidation (`feedback.py`)**
   - Records `blind_solver_mismatch`, `reviewer_comment`, `failed_check`, and confirmation events as `eng:Feedback`.
   - **Untrusted feedback** (`eng:trustLevel eng:untrustedData`) is recorded with `eng:applied false` and never changes strength, status, or content without review.
   - **Trusted/reviewed feedback** (`eng:reviewedData`, `eng:operatorData`) adjusts `eng:strength` / `eng:status` / `eng:content` and records `eng:Retrieval`, `eng:Reconsolidation`, and `eng:EngramVersion` preserving the previous strength, status, and content.
5. **Privacy guard & local-only adapter (`privacy.py`)**
   - `LocalLogAdapter` reads local JSONL work logs strictly on-machine (`local_only: true`, `external_calls: 0`), strips forbidden raw-text fields (`manuscript_text`, `prompt_text`, `source_text`, `private_notes`, `raw_draft`, `raw_prompt`, `private_content`, `full_text`), and blocks forbidden path references (`/workspace/books`, `private-book-pipeline`, `/private/`, `.env`, `manuscripts/`).
   - `audit_ocel_log` verifies that no private fields or paths are present in OCEL logs and emits a structured JSON audit report.

## Privacy rules & enforcement

- **Rule**: Private repositories (`a private book pipeline repo`) and book folders (`/workspace/books`) must never be sent to external AI (including Hermes and Perplexity).
- **How enforced**:
  1. All sample logs in `examples/logs/` and all test fixtures in `tests/` are 100% synthetic and generalized (step names, synthetic IDs like `book-syn-01` / `q-syn-01`, timestamps, counts, generic error codes only — zero manuscript text, prompts, source texts, or private notes).
  2. `LocalLogAdapter` performs strictly local file I/O with zero network calls and rejects/strips disallowed raw-text fields and private path patterns before constructing OCEL logs.
  3. `python -m grounded_process_miner audit-privacy examples/logs/*.ocel.json` runs in CI and writes verifiable JSON audit reports (`examples/rdf/*.privacy.json`) recording `local_only: true`, `external_calls: 0`, and `violations: []`.

## Dependencies & licenses

| Component | Purpose | License |
|---|---|---|
| `rdflib` (`>=7.1.1,<8`) | RDF graph construction & Turtle serialization | BSD-3-Clause |
| `pyshacl` (`>=0.30,<1`) | SHACL validation against Engram Ontology v0.2.0 | Apache-2.0 |
| `pytest` (`>=8,<10`, test extra) | Unit and integration test suite | MIT |
| `hatchling` (`>=1.26`, build) | Wheel packaging | MIT |
| `Kairose-master/engram-ontology` v0.2.0 (vendored unmodified) | Vocabulary (`engram.ttl`) and SHACL shapes (`engram.shacl.ttl`) | CC BY 4.0 |
| `pm4py` | **Not used** (excluded due to AGPL-3.0; DFG, variants, and rework detection implemented directly in Python) | AGPL-3.0 (avoided) |

See `LICENSE` (Apache-2.0), `NOTICE`, and `vendor/engram-ontology/LICENSE-CC-BY-4.0.txt`.

## Usage

```bash
python -m pip install '.[test]'
python -m pytest

# Run synthetic samples end to end (mine -> feedback -> RDF -> SHACL + evidence + privacy audit)
python -m grounded_process_miner run-samples --out-dir examples/rdf

# Verify Turtle graphs (SHACL + verbatim evidence + reconsolidation + untrusted gate)
python -m grounded_process_miner verify examples/rdf/*.ttl

# Verify privacy invariants on OCEL 2.0 logs
python -m grounded_process_miner audit-privacy examples/logs/*.ocel.json
```

## Apply evaluation gates

```bash
python -m grounded_process_miner apply-gates \
  --memory examples/rdf/book-pipeline.ttl \
  --memory examples/rdf/question-review.ttl \
  --records tests/fixtures/eval-exp1-records.ttl \
  --timestamp 2027-01-01T17:56:23+09:00 \
  --out .pytest_cache/gate-loop-demo/applied.ttl
```

Dry-run is the default: read the JSON diff on stdout or save it with `--report <json>`. Add `--apply` to write Turtle after SHACL and the existing `verify` checks pass. Neither mode overwrites the inputs. The exp1 fixture has no RDF activity timestamps, so this example supplies an explicit timestamp. Without an override, the loop uses the evaluation's generated/end time or an associated activity time from the records. A gate that would apply without an unambiguous time requires `--timestamp`.

- Trust requires exactly one used evaluation of the same engram with `eval:reviewed true`. Unreviewed or mismatched gates never update memory.
- A trusted `eng:promoted` gate with `eng:evaluationPassed true` activates a candidate and adds its `eng:promotedBy` link without removing existing links. It reinforces an active engram by `0.10` up to `1.00`, and never reactivates an archived engram. A promotion without a passing result is not applied.
- Newly mined procedures carry `miner:supportKind "frequent"` and `miner:qualityVerified false`: repetition is not evidence of good outcomes. `apply-gates` holds promotion or reinforcement for these procedures with `frequent_without_quality_signal` unless a reviewed, passing `eng:Evaluation` of the same engram carries `eval:outcomeQuality true`. This can be the gate's own evaluation or a separate outcome evaluation; a passing evidence check alone is not enough. On application, the loop sets `miner:qualityVerified true` and links the outcome with `miner:qualityEvaluation`. Untagged legacy graphs are unchanged. The explicit `mine --promote-candidates` sample/bootstrap override remains available and does not certify outcome quality.
- A trusted `eng:held` gate with an explicit `eng:evaluationPassed false` retires the engram to `eng:archived` and caps its strength at `0.10`. Untested, unreviewed, and other held gates make no change.
- Untrusted feedback is copied with `eng:applied false`. Other feedback is copied but not applied by this command.
- Each applied gate preserves the old content, status, and strength in a version and links its reconsolidation to both the gate and the evaluation. Gate-derived activity IDs make reruns with the same records idempotent. Gates run in URI order; merging memory files preserves all engram URIs and gives conflicting legacy feedback histories in later files distinct `/merge/<input-number>` URIs so their versions remain verifiable. Anonymous record resources get stable, document-scoped identifiers so they do not duplicate on reruns.

## Classify blind-solve mismatches

Give `classify-mismatches` a JSON list of records. Each record needs a stable, graph-wide `mismatch_id`. For example:

```json
[
  {"mismatch_id": "q-01-round-1", "reviewed": true, "cause": "answer_key_error"},
  {"mismatch_id": "q-02-round-1", "reviewed": true, "item_valid": true, "answer_key_correct": true, "solver_correct": false},
  {"mismatch_id": "q-03-round-1"}
]
```

`reviewed: true` is an assertion from the caller that the findings were adjudicated, not something the classifier infers from conflicting answers. Supply either a reviewed `cause` or all three boolean checks with exactly one failure. Missing, contradictory, or inconclusive findings produce a `miner:HumanReviewHold`. A `solver_mistake` records a `miner:SolverNote` without changing any engram.

An `item_error` penalizes only engrams with `miner:step` tags `draft`, `drafting`, `item_creation`, or `item-creation`. An `answer_key_error` uses `answer_key`, `answer-key`, `verification`, `answer_key_verification`, or `answer-key-verification`. The value can be the literal tag or a resource with a single `miner:stepName` literal. Tag only engrams responsible for that step; evidence that merely mentions the step does not qualify. In a multi-tenant graph, penalty records must also supply `tenant` (the IRI in `eng:tenant`).

```bash
python -m grounded_process_miner classify-mismatches \
  --memory tagged-memories.ttl --mismatches mismatches.json \
  --dry-run --out updated.ttl --report mismatch-report.json
```

Remove `--dry-run` to write validated Turtle to `--out`. Without `--report`, JSON goes to stdout. The strength penalty defaults to `0.10` (`--delta` accepts a value from `0` to `1`); strength never drops below zero, and status and content are unchanged. Every actual change preserves the previous state in an `eng:EngramVersion` and links the `eng:Reconsolidation` to the mismatch audit record. Retrying a recorded ID does not reapply the penalty, even after a Turtle round-trip. Use `--timestamp` for a reproducible audit time.

## Sample verification results

- **`examples/rdf/book-pipeline.ttl`**: 16 procedural memories, 16/16 with verified evidence segments (110 segments, 0 mismatches), 3 applied feedback events with 3 preserved `eng:EngramVersion` snapshots, 1 untrusted feedback kept `eng:applied false`, SHACL `Conforms: True`.
- **`examples/rdf/question-review.ttl`**: 8 procedural memories, 8/8 with verified evidence segments (61 segments, 0 mismatches), 3 applied feedback events with 3 preserved `eng:EngramVersion` snapshots, 1 untrusted feedback kept `eng:applied false`, SHACL `Conforms: True`.
- **Privacy audit**: 35 book-pipeline records + 24 question-review records scanned, `local_only: true`, `external_calls: 0`, 0 violations.

