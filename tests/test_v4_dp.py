import numpy as np
from mvunlearn.v4.factory import dp_steps
from mvunlearn.v3.anchors import scales,epsilon,gaussian_statistics

def test_refine_accountant_one_and_two_steps():
    radii=np.array([2.,3.,4.])
    for t in (1,2):
        ss,sc=scales(radii,1.,t)
        total=sum(t*(r*r/(2*s*s)+1/(2*sc*sc)) for r,s in zip(radii,ss))
        assert abs(total-1)<1e-12
    assert abs(epsilon(1)-7.786140424415112)<1e-10

def test_refine_noise_and_projection(toy):
    ss,sc=scales([2.,3.],1.,1);rng=np.random.default_rng(11)
    noise,count=gaussian_statistics(np.zeros((1000,80)),np.zeros(1000),ss[0],sc,rng)
    assert abs(noise.std()/ss[0]-1)<.02 and abs(count.std()/sc-1)<.08
    centres=dp_steps(toy,[x[::12] for x in toy],[2.,3.],1.,1,12)
    assert all(np.linalg.norm(a,axis=1).max()<=r+1e-12 for a,r in zip(centres,[2.,3.]))
