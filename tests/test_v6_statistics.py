import numpy as np
from mvunlearn.v6.statistics_reporting import paired_record_bootstrap

def test_paired_bootstrap_reuses_records_and_preserves_ties():
    scores=np.array([1.,2.,2.,0.,1.,2.,3.])
    a,t,f,ft=paired_record_bootstrap(scores,scores,3,np.random.default_rng(8),count=100)
    np.testing.assert_array_equal(a,f);np.testing.assert_array_equal(t,ft)
    assert np.all((a>=0)&(a<=1)) and np.all((t>=0)&(t<=1))

def test_bootstrap_perfectly_separated_unbalanced_controls():
    s=np.r_[np.full(4,2.),np.zeros(37)]
    a,t,f,ft=paired_record_bootstrap(s,s,4,np.random.default_rng(8),count=100)
    np.testing.assert_array_equal(a,np.ones(100));np.testing.assert_array_equal(t,np.ones(100))

def test_joint_bootstrap_is_bit_identical_to_each_paired_comparison():
    from mvunlearn.v6.statistics_reporting import joint_record_bootstrap
    scores={'FRESH-RETRAIN':np.array([1.,2.,2.,0.,1.,2.,3.]),
        'delete':np.array([2.,0.,1.,2.,1.,1.,3.]),'constant':np.ones(7)}
    joint=joint_record_bootstrap(scores,3,np.random.default_rng(81),count=137)
    for method,values in scores.items():
        a,t,f,ft=paired_record_bootstrap(values,scores['FRESH-RETRAIN'],3,np.random.default_rng(81),count=137)
        np.testing.assert_array_equal(joint[method],np.stack((a,t)))
        np.testing.assert_array_equal(joint['FRESH-RETRAIN'],np.stack((f,ft)))

def test_attack_and_bootstrap_modules_import_no_private_seed_service():
    import subprocess,sys
    from pathlib import Path
    subprocess.run([sys.executable,'-c',"import mvunlearn.v6.attack_scores,mvunlearn.v6.statistics_reporting,sys; assert 'mvunlearn.v3.private_noise' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[2],check=True)
