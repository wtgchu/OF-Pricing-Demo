from pathlib import Path
import pandas as pd
from demo_coverage import FEATURED_TRADES,coverage_status
from quote_choice import SUPPORTED_SYNTHETIC_MARKETS
from pricing_reference import historical_of_reference
P=Path(__file__).parent/'data'
def test_every_featured_trade_is_complete():
    n=pd.read_csv(P/'service_costs.csv');h=pd.read_csv(P/'shipments.csv');c=pd.read_csv(P/'capacity.csv')
    for name,t in FEATURED_TRADES.items():
        result=coverage_status(t,n,h,c,SUPPORTED_SYNTHETIC_MARKETS)
        assert all(result.values()),(name,result)
        ref=historical_of_reference(h,t['POL'],t['POD'],t['CNTR'])
        assert ref['status']=='ok' and not ref['proxy'],(name,ref)
def test_no_same_country_featured_trades():
    assert all(t['POL'][:2]!=t['POD'][:2] for t in FEATURED_TRADES.values())
def test_public_workspace_has_no_upload_controls():
    source=(Path(__file__).parent/'app.py').read_text()
    assert 'st.file_uploader(' not in source
    assert "if page == PAGES[4]:" in source
