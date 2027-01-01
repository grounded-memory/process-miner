import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import RDF

from grounded_process_miner.cause_classifier import (
    MismatchClassification,
    apply_step_targeted_adjustments,
    classify_mismatch,
)
from grounded_process_miner.rdf_mapper import ENG, MINER, PROV

ROOT = Path(__file__).resolve().parents[1]
NS = Namespace('https://example.test/mismatches/')
STAMP = '2026-08-02T12:00:00Z'


def reviewed(cause, key=None, **extra):
    return {'mismatch_id': key or cause, 'reviewed': True, 'cause': cause, **extra}


@pytest.fixture
def tagged():
    graph = Graph().parse(ROOT / 'examples/rdf/question-review.ttl', format='turtle')
    draft, key, solver, unrelated, *rest = sorted(graph.subjects(RDF.type, ENG.Engram))
    graph.add((draft, MINER.step, Literal('item_creation')))
    graph.add((draft, MINER.step, Literal('drafting')))  # Overlapping tags must not double-charge.
    graph.add((key, MINER.step, NS.verification))
    graph.add((NS.verification, MINER.stepName, Literal('verification')))
    graph.add((solver, MINER.step, Literal('blind_solve')))
    graph.add((unrelated, MINER.step, Literal('editing')))
    return graph, draft, key, solver, unrelated, rest[0]


@pytest.mark.parametrize('cause,step,action', [
    ('item_error', 'draft', 'adjust_strength'),
    ('answer_key_error', 'answer_key', 'adjust_strength'),
    ('solver_mistake', 'blind_solve', 'solver_note'),
])
def test_reviewed_classifications(cause, step, action):
    result = classify_mismatch(reviewed(cause))
    assert isinstance(result, MismatchClassification)
    assert (result.cause, result.responsible_step, result.action) == (cause, step, action)
    assert result.reason


@pytest.mark.parametrize('checks,expected', [
    ((False, True, True), 'item_error'),
    ((True, False, True), 'answer_key_error'),
    ((True, True, False), 'solver_mistake'),
    ((True, True, True), 'ambiguous_human_review'),
    ((False, True, False), 'ambiguous_human_review'),
    ((None, True, False), 'ambiguous_human_review'),
    ((1, True, False), 'ambiguous_human_review'),
])
def test_reviewed_checks(checks, expected):
    assert classify_mismatch({'reviewed': True, **dict(zip(
        ('item_valid', 'answer_key_correct', 'solver_correct'), checks,
    ))}).cause == expected


@pytest.mark.parametrize('record,reason', [
    ({'expected_answer': 'A', 'solver_answer': 'B'}, 'missing_review'),
    ({'cause': 'item_error', 'reviewed': 'true'}, 'missing_review'),
    ({'reviewed': True}, 'missing_review_findings'),
    (reviewed('ambiguous_human_review'), 'review_inconclusive'),
    (reviewed('other'), 'unknown_review_cause'),
    (reviewed('solver_mistake', item_valid=False, answer_key_correct=True, solver_correct=True),
     'non_unique_or_conflicting_cause'),
])
def test_insufficient_or_conflicting_evidence_holds(record, reason):
    result = classify_mismatch(record)
    assert result == MismatchClassification('ambiguous_human_review', None, 'human_review_hold', reason)


def test_targeted_adjustment_preserves_history_and_replays(tagged):
    graph, draft, key, solver, unrelated, untagged = tagged
    records = [reviewed(cause) for cause in ('item_error', 'answer_key_error', 'solver_mistake')]
    records.append({'mismatch_id': 'disagreement'})
    original = set(graph)
    result, report = apply_step_targeted_adjustments(graph, records, timestamp=STAMP, delta=Decimal('0.14'))
    assert set(graph) == original
    assert report['conforms'] and report['shacl_conforms']
    assert report['outcomes'] == {'adjusted': 2, 'solver_note': 1, 'human_review_hold': 1}
    for entry, target in zip(report['mismatches'], (draft, key)):
        change, = entry['adjustments']
        audit, version, recon = map(URIRef, (entry['audit'], change['version'], change['reconsolidation']))
        assert change['engram'] == str(target)
        assert result.value(target, ENG.strength).value == graph.value(target, ENG.strength).value - Decimal('0.14')
        assert (version, RDF.type, ENG.EngramVersion) in result
        assert (version, ENG.versionOf, target) in result
        assert (recon, ENG.reconsolidatedEngram, target) in result
        assert (recon, PROV.generated, version) in result and (recon, PROV.used, audit) in result
        for predicate in (ENG.strength, ENG.content, ENG.status):
            assert result.value(version, predicate) == graph.value(target, predicate)
            if predicate != ENG.strength:
                assert result.value(target, predicate) == graph.value(target, predicate)
    for entry, kind in zip(report['mismatches'][2:], (MINER.SolverNote, MINER.HumanReviewHold)):
        assert not entry['adjustments'] and (URIRef(entry['audit']), RDF.type, kind) in result
    for untouched in (solver, unrelated, untagged):
        assert set(result.predicate_objects(untouched)) == set(graph.predicate_objects(untouched))
    for kind in (ENG.EngramVersion, ENG.Reconsolidation):
        prior = set(graph.subjects(RDF.type, kind))
        assert len(set(result.subjects(RDF.type, kind)) - prior) == 2
        for node in prior:
            assert set(result.predicate_objects(node)) == set(graph.predicate_objects(node))
    reloaded = Graph().parse(data=result.serialize(format='turtle'), format='turtle')
    again, replay = apply_step_targeted_adjustments(reloaded, records, delta=Decimal('0.40'))
    assert replay['outcomes'] == {'already_recorded': 4} and isomorphic(result, again)


def test_no_target_zero_floor_and_duplicate_ids(tagged):
    graph, draft, key, *_ = tagged
    graph.remove((key, MINER.step, None))
    graph.set((draft, ENG.strength, Literal(Decimal('0.02'))))
    item = reviewed('item_error')
    records = [item, item, reviewed('item_error', 'another'), reviewed('answer_key_error')]
    result, report = apply_step_targeted_adjustments(graph, records, timestamp=STAMP)
    assert report['conforms'] and result.value(draft, ENG.strength).value == 0
    assert report['outcomes'] == {'adjusted': 1, 'already_recorded': 1, 'no_strength_change': 2}
    with pytest.raises(ValueError, match='Conflicting mismatch record'):
        apply_step_targeted_adjustments(result, [reviewed('solver_mistake', 'item_error')], timestamp=STAMP)


def test_multi_tenant_adjustment_requires_and_respects_scope(tagged):
    graph, draft, _, _, _, other = tagged
    graph.add((NS.otherTenant, RDF.type, ENG.Tenant))
    graph.set((other, ENG.tenant, NS.otherTenant))
    graph.add((other, MINER.step, Literal('draft')))
    with pytest.raises(ValueError, match='Specify a tenant'):
        apply_step_targeted_adjustments(graph, [reviewed('item_error')])
    result, report = apply_step_targeted_adjustments(graph, [reviewed('item_error', tenant=str(NS.otherTenant))])
    assert report['conforms']
    assert [change['engram'] for change in report['mismatches'][0]['adjustments']] == [str(other)]
    assert result.value(draft, ENG.strength) == graph.value(draft, ENG.strength)


@pytest.mark.parametrize('delta', ('-1', '1.01', 'NaN', 'Infinity', 'invalid'))
def test_invalid_delta_rejected(delta):
    with pytest.raises(ValueError, match='delta'):
        apply_step_targeted_adjustments(Graph(), [], delta=delta)


def test_cli_dry_run_apply_verify_and_protect_inputs(tmp_path, tagged):
    graph, *_ = tagged
    memory, records, out, report = [tmp_path / name for name in ('memory.ttl', 'records.json', 'out.ttl', 'report.json')]
    graph.serialize(memory, format='turtle')
    records.write_text(json.dumps([reviewed('item_error'), {'mismatch_id': 'unreviewed'}]))
    originals = memory.read_bytes(), records.read_bytes()

    def run(*args):
        return subprocess.run([sys.executable, '-m', 'grounded_process_miner', *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, check=False)

    args = ('classify-mismatches', '--memory', memory, '--mismatches', records, '--timestamp', STAMP)
    dry = run(*args, '--out', out, '--dry-run', '--report', report)
    assert dry.returncode == 0, dry.stderr
    preview = json.loads(report.read_text())
    assert preview['dry_run'] and not out.exists()
    applied = run(*args, '--out', out)
    assert applied.returncode == 0, applied.stderr
    assert json.loads(applied.stdout) == dict(preview, dry_run=False)
    assert run('verify', out).returncode == 0
    assert run(*args, '--out', memory).returncode == 1
    assert run(*args, '--dry-run', '--report', records).returncode == 1
    assert (memory.read_bytes(), records.read_bytes()) == originals
    graph.remove((None, ENG.content, None))
    invalid = tmp_path / 'invalid.ttl'
    graph.serialize(invalid, format='turtle')
    saved = out.read_bytes()
    failure = run('classify-mismatches', '--memory', invalid, '--mismatches', records, '--out', out)
    assert failure.returncode != 0 and out.read_bytes() == saved
