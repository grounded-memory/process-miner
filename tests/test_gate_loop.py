import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace
from rdflib.compare import isomorphic
from rdflib.namespace import RDF

from grounded_process_miner.gate_loop import EVAL, apply_gates
from grounded_process_miner.miner import mine_ocel_log
from grounded_process_miner.ocel import load_ocel_json
from grounded_process_miner.rdf_mapper import ENG, MINER, PROV, _datetime_literal, map_mining_report_to_rdf

ROOT = Path(__file__).resolve().parents[1]
MEMORIES = [ROOT / 'examples/rdf' / f'{name}.ttl' for name in ('book-pipeline', 'question-review')]
RECORDS = ROOT / 'tests/fixtures/eval-exp1-records.ttl'
NS = Namespace('https://example.test/gate-loop/')
STAMP = '2026-08-02T12:00:00Z'


@pytest.fixture
def memory():
    return Graph().parse(MEMORIES[0], format='turtle')


@pytest.fixture
def active(memory):
    return sorted(memory.subjects(ENG.status, ENG.active))[0]


def make_records(subject, *, decision=ENG.promoted, passed=True, reviewed=True, evaluation=NS.evaluation):
    records = Graph()
    for triple in (
        (NS.gate, RDF.type, ENG.EvalGate),
        (NS.gate, ENG.gateSubject, subject),
        (NS.gate, ENG.usedEvaluation, evaluation),
        (NS.gate, ENG.gateDecision, decision),
        (evaluation, RDF.type, ENG.Evaluation),
        (evaluation, ENG.evaluationOf, subject),
        (evaluation, ENG.evaluationPassed, Literal(passed)),
        (evaluation, EVAL.reviewed, Literal(reviewed)),
        (evaluation, PROV.generatedAtTime, _datetime_literal(STAMP)),
    ):
        records.add(triple)
    return records


def run_cli(*args):
    return subprocess.run([sys.executable, '-m', 'grounded_process_miner', 'apply-gates', *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, check=False)


def test_reinforce_preserves_complete_version_and_uses_both_sources(memory, active):
    memory.set((active, ENG.strength, Literal(Decimal('0.97'))))
    records = make_records(active)
    graph, report = apply_gates(memory, records)
    entry, = report['gates']
    assert report['conforms'] and report['shacl_conforms']
    assert entry['outcome'] == 'reinforced'
    assert entry['before'] == {'status': 'active', 'strength': 0.97}
    assert entry['after'] == {'status': 'active', 'strength': 1.0}
    version, recon, retrieval = NS['gate/loop/version'], NS['gate/loop/reconsolidation'], NS['gate/loop/retrieval']
    assert (entry['version'], entry['reconsolidation']) == (str(version), str(recon))
    assert (recon, RDF.type, ENG.Reconsolidation) in graph
    assert (recon, ENG.reconsolidatedEngram, active) in graph
    assert (recon, ENG.triggeredBy, retrieval) in graph
    assert (recon, PROV.generated, version) in graph
    assert (retrieval, RDF.type, ENG.Retrieval) in graph
    assert (retrieval, ENG.retrievedEngram, active) in graph
    assert set(graph.objects(recon, PROV.used)) == {NS.gate, NS.evaluation}
    assert (version, RDF.type, ENG.EngramVersion) in graph
    assert (version, ENG.versionOf, active) in graph
    for predicate in (ENG.status, ENG.strength, ENG.content):
        assert graph.value(version, predicate) == memory.value(active, predicate)
    for node, predicate in ((version, PROV.generatedAtTime), (recon, PROV.startedAtTime)):
        assert graph.value(node, predicate).toPython() == _datetime_literal(STAMP).toPython()
    assert graph.value(active, ENG.strength).toPython() == Decimal('1.00')
    assert set(records) <= set(graph)


def test_promote_candidate_keeps_existing_promotion_links(memory, active):
    prior = set(memory.objects(active, ENG.promotedBy))
    assert prior
    memory.set((active, ENG.status, ENG.candidate))
    graph, report = apply_gates(memory, make_records(active))
    assert report['conforms'] and report['outcomes'] == {'promoted': 1}
    assert graph.value(active, ENG.status) == ENG.active
    assert graph.value(active, ENG.strength) == memory.value(active, ENG.strength)
    assert set(graph.objects(active, ENG.promotedBy)) == prior | {NS.gate}
    assert graph.value(NS['gate/loop/version'], ENG.status) == ENG.candidate


@pytest.fixture
def frequent():
    log = load_ocel_json(ROOT / 'examples/logs/question-review-synthetic.ocel.json')
    report = mine_ocel_log(log)
    graph, _, engrams = map_mining_report_to_rdf(log, report)
    return graph, report, engrams


def test_mined_procedures_label_frequency_without_asserting_quality(frequent):
    graph, report, engrams = frequent
    assert {candidate.kind for candidate in report.candidates} == {'procedure', 'error'}
    for candidate in report.candidates:
        subject = engrams[candidate.candidate_id]
        if candidate.kind == 'procedure':
            assert candidate.support_kind == 'frequent'
            assert graph.value(subject, MINER.supportKind) == Literal('frequent')
            assert graph.value(subject, MINER.qualityVerified) == Literal(False)
            assert graph.value(subject, ENG.status) == ENG.candidate
        else:
            assert candidate.support_kind is None
            assert (subject, MINER.supportKind, None) not in graph
            assert (subject, MINER.qualityVerified, None) not in graph


@pytest.mark.parametrize('quality', ['absent', 'unreviewed', 'failed', 'wrong_subject'])
def test_frequent_procedure_holds_without_passing_outcome(frequent, quality):
    memory, _, engrams = frequent
    subject, other = list(engrams.values())[:2]
    records = make_records(subject)
    records.add((NS.evaluation, EVAL.evidencePassed, Literal(True)))
    if quality != 'absent':
        for triple in (
            (NS.outcome, RDF.type, ENG.Evaluation),
            (NS.outcome, ENG.evaluationOf, other if quality == 'wrong_subject' else subject),
            (NS.outcome, ENG.evaluationPassed, Literal(quality != 'failed')),
            (NS.outcome, EVAL.reviewed, Literal(quality != 'unreviewed')),
            (NS.outcome, EVAL.outcomeQuality, Literal(True)),
        ):
            records.add(triple)
    graph, report = apply_gates(memory, records)
    entry, = report['gates']
    assert report['conforms'] and entry['outcome'] == 'held: no change'
    assert entry['reason'] == 'frequent_without_quality_signal'
    assert entry['before'] == entry['after'] and entry['version'] is None
    assert set(graph) == set(memory) | set(records)


def test_frequent_procedure_promotes_when_reviewed_outcome_arrives(frequent):
    memory, _, engrams = frequent
    subject = next(iter(engrams.values()))
    records = make_records(subject)
    held_graph, _ = apply_gates(memory, records)
    for triple in (
        (NS.outcome, RDF.type, ENG.Evaluation),
        (NS.outcome, ENG.evaluationOf, subject),
        (NS.outcome, ENG.evaluationPassed, Literal(True)),
        (NS.outcome, EVAL.reviewed, Literal(True)),
        (NS.outcome, EVAL.outcomeQuality, Literal(True)),
    ):
        records.add(triple)
    graph, report = apply_gates(held_graph, records)
    assert report['conforms'] and report['outcomes'] == {'promoted': 1}
    assert graph.value(subject, ENG.status) == ENG.active
    assert graph.value(subject, MINER.supportKind) == Literal('frequent')
    assert graph.value(subject, MINER.qualityVerified) == Literal(True)
    assert graph.value(subject, MINER.qualityEvaluation) == NS.outcome
    assert (NS['gate/loop/reconsolidation'], PROV.used, NS.outcome) in graph
    replay, report = apply_gates(graph, records)
    assert report['outcomes'] == {'already applied': 1} and isomorphic(graph, replay)


@pytest.mark.parametrize('old,new', [('0.60', '0.10'), ('0.05', '0.05')])
def test_reviewed_failed_hold_retires_without_deletion(memory, active, old, new):
    memory.set((active, ENG.strength, Literal(Decimal(old))))
    graph, report = apply_gates(memory, make_records(active, decision=ENG.held, passed=False))
    assert report['conforms'] and report['outcomes'] == {'retired': 1}
    assert graph.value(active, ENG.status) == ENG.archived
    assert graph.value(active, ENG.strength).toPython() == Decimal(new)
    assert graph.value(NS['gate/loop/version'], ENG.strength).toPython() == Decimal(old)
    assert set(memory.subjects(RDF.type, ENG.Engram)) == set(graph.subjects(RDF.type, ENG.Engram))
    assert set(memory.subjects(RDF.type, ENG.EngramVersion)) < set(graph.subjects(RDF.type, ENG.EngramVersion))


@pytest.mark.parametrize('decision,passed,reviewed,status,outcome,conforms', [
    (ENG.held, True, False, ENG.active, 'held: no change', True),
    (ENG.held, False, False, ENG.active, 'held: no change', True),
    (ENG.held, True, True, ENG.active, 'held: no change', True),
    (ENG.promoted, True, False, ENG.active, 'skipped: untrusted or unreviewed', True),
    (ENG.promoted, False, True, ENG.active, 'skipped: not applicable', False),
    (ENG.promoted, True, True, ENG.archived, 'skipped: archived', True),
])
def test_non_applicable_gates_leave_engram_unchanged(memory, active, decision, passed, reviewed, status,
                                                      outcome, conforms):
    memory.set((active, ENG.status, status))
    records = make_records(active, decision=decision, passed=passed, reviewed=reviewed)
    records.remove((NS.evaluation, PROV.generatedAtTime, None))
    graph, report = apply_gates(memory, records)
    assert report['shacl_conforms'] is conforms
    entry, = report['gates']
    assert entry['trusted'] is reviewed and entry['outcome'] == outcome
    assert entry['before'] == entry['after'] and entry['version'] is None
    assert set(graph) == set(memory) | set(records)


@pytest.mark.parametrize('problem', ['multiple', 'mismatched', 'ambiguous review'])
def test_invalid_review_evidence_does_not_apply(memory, active, problem):
    records = make_records(active, decision=ENG.held, passed=False)
    if problem == 'multiple':
        records.add((NS.gate, ENG.usedEvaluation, NS.other))
    elif problem == 'mismatched':
        other = next(node for node in memory.subjects(RDF.type, ENG.Engram) if node != active)
        records.set((NS.evaluation, ENG.evaluationOf, other))
    else:
        records.add((NS.evaluation, EVAL.reviewed, Literal(False)))
    graph, report = apply_gates(memory, records)
    assert report['gates'][0]['trusted'] is False
    assert report['outcomes'] == {'held: no change': 1}
    assert set(graph) == set(memory) | set(records)


def test_feedback_only_never_applies(memory, active):
    records = Graph()
    for item, trust, applied in ((NS.untrusted, ENG.untrustedData, True), (NS.trusted, ENG.reviewedData, False)):
        for triple in (
            (item, RDF.type, ENG.Feedback), (item, ENG.feedbackAbout, active),
            (item, ENG.feedbackVerdict, ENG.confirm), (item, ENG.trustLevel, trust),
            (item, ENG.applied, Literal(applied)), (item, ENG.tenant, memory.value(active, ENG.tenant)),
        ):
            records.add(triple)
    graph, report = apply_gates(memory, records)
    assert report['conforms'] and report['before'] == report['after']
    assert set(graph.predicate_objects(active)) == set(memory.predicate_objects(active))
    assert set(graph.objects(NS.untrusted, ENG.applied)) == {Literal(False)}
    assert records.value(NS.untrusted, ENG.applied) == Literal(True)
    assert {item['outcome'] for item in report['feedback']} == {'untrusted: not applied', 'ignored'}


def test_timestamp_fallback_override_and_blank_node_rerun(memory, active):
    evaluation, activity = BNode(), BNode()
    records = make_records(active, evaluation=evaluation)
    records.remove((evaluation, PROV.generatedAtTime, None))
    records.add((evaluation, PROV.wasGeneratedBy, activity))
    with pytest.raises(ValueError, match='provide --timestamp'):
        apply_gates(memory, records)
    records.add((activity, PROV.endedAtTime, Literal(_datetime_literal(STAMP).toPython())))
    graph, report = apply_gates(memory, records)
    assert report['conforms']
    version = NS['gate/loop/version']
    assert graph.value(version, PROV.generatedAtTime).toPython() == _datetime_literal(STAMP).toPython()
    graph2, report2 = apply_gates(Graph().parse(data=graph.serialize(), format='turtle'),
                                  Graph().parse(data=records.serialize(), format='turtle'))
    assert report2['outcomes'] == {'already applied': 1} and isomorphic(graph, graph2)
    override = '2026-08-03T11:00:00+00:00'
    overridden, _ = apply_gates(memory, records, timestamp=override)
    assert overridden.value(version, PROV.generatedAtTime).toPython() == _datetime_literal(override).toPython()


def test_exp1_real_data_dry_run_apply_and_rerun(tmp_path):
    out = tmp_path / 'applied.ttl'
    dry_report = tmp_path / 'dry.json'
    sources = {path: path.read_bytes() for path in (*MEMORIES, RECORDS)}
    args = ['--memory', MEMORIES[0], '--memory', MEMORIES[1], '--records', RECORDS, '--out', out,
            '--timestamp', STAMP]
    dry = run_cli(*args, '--report', dry_report)
    assert dry.returncode == 0, dry.stderr
    assert not out.exists()
    preview = json.loads(dry_report.read_text())
    assert preview['dry_run'] and preview['conforms'] and len(preview['diff']) == 21
    assert preview['outcomes'] == {'reinforced': 13, 'held: no change': 7}
    assert preview['before']['engram_versions'] == 6 and preview['after']['engram_versions'] == 19
    assert preview['before']['reconsolidations'] == 6 and preview['after']['reconsolidations'] == 19
    assert preview['before']['engrams_by_status'] == preview['after']['engrams_by_status']
    assert preview['validation']['preserved_versions_count'] == 6
    applied = run_cli(*args, '--apply')
    assert applied.returncode == 0, applied.stderr
    assert json.loads(applied.stdout) == dict(preview, dry_run=False)
    graph = Graph().parse(out, format='turtle')
    assert set(graph.subjects(RDF.type, ENG.Engram)) == {
        node for path in MEMORIES for node in Graph().parse(path, format='turtle').subjects(RDF.type, ENG.Engram)
    }
    assert all((node, RDF.type, ENG.EngramVersion) in graph for path in MEMORIES
               for node in Graph().parse(path, format='turtle').subjects(RDF.type, ENG.EngramVersion))
    rerun_path = tmp_path / 'rerun.ttl'
    rerun = run_cli('--memory', out, '--records', RECORDS, '--out', rerun_path, '--apply')
    assert rerun.returncode == 0, rerun.stderr
    assert json.loads(rerun.stdout)['outcomes'] == {'already applied': 13, 'held: no change': 7}
    assert isomorphic(graph, Graph().parse(rerun_path, format='turtle'))
    assert all(path.read_bytes() == contents for path, contents in sources.items())


def test_cli_rejects_invalid_graph_and_protects_inputs(tmp_path, active):
    records = tmp_path / 'bad.ttl'
    make_records(active, passed=False).serialize(records, format='turtle')
    saved = records.read_bytes()
    out = tmp_path / 'out.ttl'
    out.write_text('existing sentinel')
    args = ['--memory', MEMORIES[0], '--records', records]
    invalid = run_cli(*args, '--out', out, '--apply')
    assert invalid.returncode != 0 and not json.loads(invalid.stdout)['shacl_conforms']
    assert out.read_text() == 'existing sentinel'
    for extra in (['--out', records, '--apply'], ['--out', out, '--report', records],
                  ['--out', out, '--report', out]):
        protected = run_cli(*args, *extra)
        assert protected.returncode != 0
    assert records.read_bytes() == saved and out.read_text() == 'existing sentinel'
