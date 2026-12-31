import numpy as np
import pandas as pd
import pytest
from demand_price import generate_panel,fit_dpf,optimize_dpf_voyage

@pytest.fixture(scope='module')
def fit():return fit_dpf(generate_panel(250,seed=2026))

def scenario(fit,cap=90,pickup=20,weight=None):
    comp=pd.DataFrame({'POD':['B'],'DEMAND_TEU':[35.],'MC_PER_TEU':[95.]})
    return optimize_dpf_voyage(fit,250,280,100,pickup,'A>B>C','A','C',comp,[cap,cap],
        draws=8,holdout_draws=20,seed=17,remaining_tons_by_leg=weight)

def test_generator_reproducible():
    assert generate_panel(250).equals(generate_panel(250))
def test_price_variation_and_seasonality():
    d=generate_panel(250)
    assert d.OF.nunique()>100 and d.holiday.sum()>0

def test_chronological_holdout_and_negative_elasticity(fit):
    assert fit['test_n']>20 and fit['train_n']>fit['test_n']
    assert fit['elasticity']<0
    assert fit['mae']<fit['baseline_mae']

def test_recommendation_current_comparison(fit):
    r=scenario(fit)
    assert r['best']['Expected voyage future MC3']>=r['current']['Expected voyage future MC3']-1e-6
    assert r['holdout']['ci95_low']<=r['holdout']['mean_delta']<=r['holdout']['ci95_high']

def test_no_new_demand_no_uplift(fit):
    r=scenario(fit,pickup=0)
    assert r['holdout']['mean_delta']==0
    assert not r['holdout']['supported_uplift']

def test_capacity_binding(fit):
    r=scenario(fit,cap=2)
    assert r['curve']['Expected new CNTR'].max()<=2+1e-6

def test_bwa_binding(fit):
    r=scenario(fit,cap=100,weight=[12,12])
    assert r['curve']['Expected new CNTR'].max()<=1+1e-6

def test_invalid_routing(fit):
    with pytest.raises(ValueError):
        optimize_dpf_voyage(fit,250,280,100,10,'A>B>C','C','A',pd.DataFrame(),[90,90])
