"""Final artifact/provenance checks; excludes ignored working state from hashes."""
import json
import subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,OUTPUT,digest,preservation,elapsed_accounting


def verify_results(visual_review=False):
    manifest=json.loads((OUTPUT/'run_manifest.json').read_text())
    assert manifest['status']=='Complete'
    assert manifest['reference_seed_protocol']==2
    from .paper import readme
    protected=preservation()
    upstream=json.loads((OUTPUT/'ginart_provenance.json').read_text());clone=ROOT/'third_party/deletion-efficient-kmeans'
    commit=subprocess.check_output(['git','-C',str(clone),'rev-parse','HEAD'],text=True).strip();assert commit==upstream['commit']
    subprocess.run(['git','-C',str(clone),'diff','--exit-code','HEAD'],check=True,stdout=subprocess.PIPE)
    for name,sha in upstream['files'].items():assert digest(clone/name)==sha,name
    assert digest(OUTPUT/'provenance/Ginart_LICENSE.md')==upstream['files']['LICENSE.md']
    for item in json.loads((OUTPUT/'provenance/arxiv_provenance.json').read_text()):assert digest(ROOT/item['path'])==item['sha256']
    utility=pd.read_csv(OUTPUT/'reservoir_utility_seeds.csv');assert len(utility)==320
    assert not utility.duplicated(['dataset','seed','prep','r_multiple']).any()
    timing=pd.read_csv(OUTPUT/'reservoir_timing.csv');assert len(timing)==320*51
    refs=pd.read_csv(OUTPUT/'reference_timing.csv');assert len(refs)==200*51
    assert len(list((OUTPUT/'cache/protocol_archive/reference_fresh_public_preliminary').glob('*/*.csv')))==40
    from .baselines import configs
    baseline=pd.read_csv(OUTPUT/'ginart_baselines.csv');variants=len(configs(manifest))
    assert len(baseline)==20*(variants+7)
    assert baseline.n_single_requests.eq(50).all() and baseline.n_stream_requests.eq(200).all()
    assert baseline.peak_traced_bytes_seed0.notna().all()
    exact=pd.read_csv(OUTPUT/'exactness.csv');assert len(exact)==792+20*(variants+2)*2
    assert exact.passed.all() and exact.labels_identical.all() and exact.max_abs_diff.lt(1e-8).all()
    distribution=pd.read_csv(OUTPUT/'distributional_test.csv');assert len(distribution)==2 and distribution.runs_per_arm.eq(200000).all()
    assert distribution.p_value.between(0,1).all() and (distribution.passed==distribution.p_value.gt(.01)).all()
    for row in baseline[baseline.method.str.startswith('DC-')].itertuples():
        sizes=json.loads(row.leaf_sizes_by_view);widths=json.loads(row.widths_by_view)
        assert all(len(view)==width and sum(view)==row.n_train and min(view)>=row.n_anchors for view,width in zip(sizes,widths))
        final=json.loads(row.final_parameters)
        assert all(sum(view)==row.n_train-200 for view in json.loads(final['leaf_sizes_by_view']))
    structure=pd.read_csv(OUTPUT/'ginart_structure.csv');assert len(structure)==20*variants*251
    for row in structure[structure.method.str.startswith('DC-')].itertuples():
        assert all(sum(view)==row.n_retained for view in json.loads(row.leaf_sizes_by_view))
    privacy=pd.read_csv(OUTPUT/'privacy_seeds.csv');assert len(privacy)==4*10*2*len(manifest['privacy_multiples'])*2*3
    memory=pd.read_csv(OUTPUT/'memory.csv');assert memory.peak_traced_bytes.ge(0).all() and memory.released_pickle_bytes.gt(0).all()
    assert (memory.private_key_bytes.le(memory.resident_cache_bytes)).all()
    assert memory.row_cache_logical_bytes.le(memory.row_cache_bytes).all()
    assert np.array_equal(memory.resident_cache_logical_row_bytes,memory.resident_cache_bytes-memory.row_cache_unused_backing_bytes)
    for name in ('F1_pareto','F2_reservoir_scaling','F3_memory'):
        assert (OUTPUT/'paper'/f'{name}.pdf').read_bytes().startswith(b'%PDF-')
        assert (OUTPUT/'paper'/f'{name}.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    decisions=pd.read_csv(OUTPUT/'decision.csv',keep_default_na=False);assert list(decisions.criterion)==['G1','G2','G3','G4','G5','G6']
    assert decisions.loc[decisions.criterion.eq('G6'),'status'].iloc[0]=='N/A'
    assert (OUTPUT/'ginart_corrections.md').exists() and len(pd.read_csv(OUTPUT/'unmodified_prototype_appendix.csv'))==4
    inventory=json.loads((OUTPUT/'raw_inventory.json').read_text())
    known={item['path'].replace('\\','/').lower() for item in inventory}
    current={str(path.relative_to(ROOT)).replace('\\','/').lower() for path in (ROOT/'data/raw').rglob('*.mat')}
    assert current==known,'Raw MAT inventory changed; reassess the optional large-data run'
    manifest.update(elapsed_accounting(manifest));manifest['budget_elapsed_seconds']=manifest['accounted_execution_seconds_lower_bound']
    manifest['verified_utc']=datetime.now(timezone.utc).isoformat();manifest['validation_status']='verified'
    (OUTPUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2));readme(manifest)
    old=json.loads((OUTPUT/'recovery_state.json').read_text())
    history=old.get('historical_recovery_state',old)
    (OUTPUT/'recovery_state.json').write_text(json.dumps(dict(status='Complete',active_phase='complete',verified_utc=manifest['verified_utc'],
        utility_cells=320,baseline_cells=len(baseline),exactness_audits=len(exact),memory_cases=67,memory_call_rows=len(memory),tests_passed=manifest['tests_passed'],
        expected_upstream_failures=manifest['expected_upstream_failures'],protected_files=protected,plots_visually_reviewed=bool(visual_review),historical_recovery_state=history),indent=2))
    sources={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in list((ROOT/'v7').glob('*.py'))+list((ROOT/'tests').glob('test_v7*.py'))+list((ROOT/'experiments').glob('*v7*.py'))}
    (OUTPUT/'source_hashes.json').write_text(json.dumps(sources,indent=2,sort_keys=True))
    artifacts={str(p.relative_to(OUTPUT)).replace('\\','/'):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'cache' not in p.relative_to(OUTPUT).parts and p.name not in ('artifact_hashes.json','verification.json') and not p.name.endswith('.log')}
    (OUTPUT/'artifact_hashes.json').write_text(json.dumps(artifacts,indent=2,sort_keys=True))
    result=dict(status='verified',protected_files=protected,unchanged_clone_commit=commit,upstream_files_hashed=len(upstream['files']),
                utility_cells=len(utility),timing_rows=len(timing),reference_timing_rows=len(refs),baseline_cells=len(baseline),deterministic_audits=len(exact),
                privacy_seed_rows=len(privacy),memory_call_rows=len(memory),tests_passed=manifest['tests_passed'],expected_upstream_failures=manifest['expected_upstream_failures'],
                plots_visually_reviewed=bool(visual_review),artifact_hashes=len(artifacts),source_hashes=len(sources))
    (OUTPUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    return result
