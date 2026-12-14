import numpy as np
from mvunlearn.v3.anchors import scales,epsilon,gaussian_statistics,dp_fit,q_fit,q_delete

def test_gaussian_noise_sd_and_accounting():
    radii=np.array([2.,5.,3.]); rho=.25; t=5
    sigma_s,sigma_c=scales(radii,rho,t)
    accounted=sum(t*(r*r/(2*s*s)+1/(2*sigma_c*sigma_c)) for r,s in zip(radii,sigma_s))
    assert abs(accounted-rho)<1e-12
    assert abs(epsilon(1)-7.786140424415112)<1e-10
    assert abs(epsilon(.25,k=3)-(2.25+2*np.sqrt(2.25*np.log(1e5))))<1e-12
    rng=np.random.default_rng(81)
    sums,counts=gaussian_statistics(np.zeros((1000,100)),np.zeros(1000),sigma_s[0],sigma_c,rng)
    assert abs(sums.std()/sigma_s[0]-1)<.02
    assert abs(counts.std()/sigma_c-1)<.06

def test_dp_projection_and_repeatability(toy):
    initial=[x[::12] for x in toy]; radii=np.array([1.,2.])
    a,_=dp_fit(toy,initial,radii,1.,43); b,_=dp_fit(toy,initial,radii,1.,43)
    for av,bv,r in zip(a,b,radii):
        np.testing.assert_array_equal(av,bv)
        assert np.linalg.norm(av,axis=1).max()<=r+1e-10

def test_q_delete_equals_full_fixed_grid_retraining(toy):
    initial=[x[::12] for x in toy]; radii=np.array([10.,10.]); deleted=np.array([1,10,25,50])
    centres,state=q_fit(toy,initial,radii,.3,49)
    updated,updated_state,trigger=q_delete(state,toy,deleted)
    keep=np.ones(72,bool); keep[deleted]=False
    cold,_=q_fit([x[keep] for x in toy],initial,radii,.3,49,offsets=state['offsets'])
    for a,b in zip(updated,cold): np.testing.assert_array_equal(a,b)
    again,again_state,_=q_delete(updated_state,[x[keep] for x in toy],[0])
    retained=[x[keep][1:] for x in toy]
    cold,_=q_fit(retained,initial,radii,.3,49,offsets=state['offsets'])
    for a,b in zip(again,cold): np.testing.assert_array_equal(a,b)
