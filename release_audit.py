from pathlib import Path
import pandas as pd
from quote_choice import train_and_validate
from pricing_model import validate_pricing_tables
P=Path(__file__).parent/'data'
d={x:pd.read_csv(P/f'{x}.csv') for x in ['service_costs','shipments','capacity','bookings','quotes','thc_tariff','eqi_master']}
a=d['service_costs'];h=d['shipments'];q=d['quotes'];c=d['capacity'];b=d['bookings']
validate_pricing_tables(a.copy(),d['thc_tariff'].copy(),d['eqi_master'].copy())
assert not (a.POL.str[:2]==a.POD.str[:2]).any()
keys=a[['SVC','POL','POD','CNTR']].drop_duplicates()
qcount=q.groupby(['SVC','POL','POD','CNTR']).size();hist=h.groupby(['POL','POD','CNTR']).VOYAGE.nunique();cap=set(zip(c.SVC,c.POD))
for r in keys.itertuples(index=False):
 assert qcount.get((r.SVC,r.POL,r.POD,r.CNTR),0)>=50
 assert hist.get((r.POL,r.POD,r.CNTR),0)>=24
 assert (r.SVC,r.POD) in cap
assert set(a.SVC)==set(b.SVC)
fit=train_and_validate(q)
assert fit['model']['Brier']<fit['baseline']['Brier']
text=f'''# Intra-Asia Release QA — synthetic data

## Reproducible automated checks

- Synthetic service IDs: **{a.SVC.nunique()}**
- Supported service–POL–POD–equipment rows: **{len(a):,}**
- Supported distinct port-pair/equipment combinations: **{len(a[['POL','POD','CNTR']].drop_duplicates()):,}**
- Exact-route quote records: **{len(q):,}**, minimum **{qcount.min()}** per service/OD/equipment
- Historical shipments: **{len(h):,}**, minimum **{hist.min()}** voyages per OD/equipment
- Voyage booking snapshots: **{len(b):,}** across **{b.VOYAGE.nunique()}** voyages
- Voyage/POD capacity records: **{len(c):,}**; all service/POD pairs covered
- No same-country port pairs; VC components reconcile; THC and EQI tables validate.
- Quote model markets: **{len(fit['market_coverage'])}**
- Quote holdout Brier: **{fit['model']['Brier']:.4f}**; constant-rate baseline: **{fit['baseline']['Brier']:.4f}**; ECE: **{fit['ece']:.4f}**
- Quote response is synthetic and deliberately price-sensitive; these statistics are not real-world market validation.

## Outstanding release boundaries

- Streamlit browser/mobile visual QA and public Cloud deployment **not executed in this environment**.
- The Pricing capacity stress test is not a fully coupled multi-leg quote opportunity-cost solver.
- Booking snapshots represent net pickup, not complete lost demand.
- Simulated policy comparisons do not prove real-carrier revenue uplift.
- Company data should be used only in a private, approved deployment.
'''
(Path(__file__).parent/'RELEASE_QA.md').write_text(text)
print(text)
