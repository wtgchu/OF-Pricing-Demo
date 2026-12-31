import pandas as pd
import pytest
from pricing_model import quote,lookup_tariff,validate_pricing_tables

class Route:
    POL='MYPKG';POD='VNHPH';CNTR='20DC';VC=155.;ORIGIN_COST=40.;TS_COST=65.;DEST_COST=50.

THC={'OTHC':55.,'DTHC':75.}

def test_terms():
    expected={'CY/CY':(155,130,245),'FI/CY':(115,75,230),'CY/FO':(105,55,220),'FI/FO':(65,0,205)}
    for term,(vc,thc,mc3) in expected.items():
        q=quote(Route(),THC,30,300,term=term)
        assert q['vc']==pytest.approx(vc)
        assert q['thc_revenue']==pytest.approx(thc)
        assert q['mc3']==pytest.approx(mc3)

def test_included():
    q=quote(Route(),THC,30,300,structure='Include both end THC')
    assert q['thc_revenue']==0
    assert q['mc3']==115

def test_soc():
    a=quote(Route(),THC,30,300);b=quote(Route(),THC,30,300,soc=True)
    assert b['mc3']-a['mc3']==30

def test_minimum_is_not_breakeven():
    q=quote(Route(),THC,30,300)
    assert q['lowest_of']==1
    assert q['break_even_of']==55

def test_per_bl():
    custom=[{'Charge':'ODOC','Amount':20,'Basis':'Per BL','Treatment':'Subject To'}]
    q=quote(Route(),THC,30,300,containers=3,bl_count=1,custom=custom)
    assert q['revenue']==3*430+20

def test_eqi_reverse():
    e=pd.read_csv('data/eqi_master.csv');t=pd.read_csv('data/thc_tariff.csv')
    assert (e.EXPORT_EQI+e.IMPORT_EQI).abs().max()<.01

def test_same_country():
    class Bad(Route):POD='MYPGU'
    with pytest.raises(ValueError):quote(Bad(),THC,0,300)

def test_tables():
    assert validate_pricing_tables(pd.read_csv('data/service_costs.csv'),pd.read_csv('data/thc_tariff.csv'),pd.read_csv('data/eqi_master.csv'))
