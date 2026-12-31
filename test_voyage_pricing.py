import numpy as np
import pandas as pd
import pytest
from voyage_pricing import optimize_voyage_prices

FIT={'beta':np.array([0.,-2.0,0.,0.,0.,0.])}
COMP=pd.DataFrame({'POD':['B','C'],'DEMAND_TEU':[5.,8.],'MC_PER_TEU':[40.,100.]})
def run(cap):
    return optimize_voyage_prices(FIT,100,100,30,15,'A>B>C','A','C',COMP,[cap,cap],draws=15,seed=9)
def test_reproducible():
    a,b=run(20),run(20)
    assert a['best']==b['best']
def test_current_in_grid():
    r=run(20)
    assert r['best']['Expected voyage future MC3']>=r['current']['Expected voyage future MC3']-1e-7
def test_capacity_limits_volume():
    r=run(2)
    assert r['curve']['Expected new CNTR'].max()<=2+1e-8
def test_invalid_rotation():
    with pytest.raises(ValueError):
        optimize_voyage_prices(FIT,100,100,30,15,'A>B>C','C','A',COMP,[20,20],draws=3)
def test_competition_changes_objective():
    r=run(5)
    assert r['competing_pods']==1

def test_independent_holdout_is_reproducible_and_not_in_sample():
    a=run(8)['holdout']
    b=run(8)['holdout']
    assert a==b
    assert a['draws']>=20
    assert a['ci95_low']<=a['mean_delta']<=a['ci95_high']

def test_no_demand_cannot_claim_uplift():
    r=optimize_voyage_prices(FIT,100,100,30,0,'A>B>C','A','C',COMP,[20,20],draws=10)
    assert r['holdout']['mean_delta']==0
    assert not r['holdout']['supported_uplift']
