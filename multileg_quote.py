"""Deterministic multi-leg quote displacement scenario, not a market price predictor.

Only OD demand with the selected POL as origin is represented. Assumed per-leg
TEU capacity is shared; weight and existing commitments are not known here.
"""
import math
import pandas as pd
from engine import allocate_multileg


def evaluate_quote(rotation, pol, pod, capacity_rows, bsa_teu, quote_teu, quote_mc):
    ports=[x.strip().upper() for x in rotation.split('>') if x.strip()]
    if len(ports)!=len(set(ports)) or pol not in ports or pod not in ports:
        return {'status':'unavailable','reason':'Selected OD is not in a unique port rotation.'}
    origin=ports.index(pol); dest=ports.index(pod)
    if dest<=origin:return {'status':'unavailable','reason':'Selected POD is not downstream of POL.'}
    if not all(math.isfinite(float(x)) for x in [bsa_teu,quote_teu,quote_mc]) or bsa_teu<=0 or quote_teu<=0:
        return {'status':'unavailable','reason':'Invalid capacity or quote inputs.'}
    legs=[f'{ports[i]}>{ports[i+1]}' for i in range(origin,len(ports)-1)]
    capacities={leg:float(bsa_teu) for leg in legs}
    if quote_teu>bsa_teu:return {'status':'infeasible','reason':'Quote exceeds assumed TEU capacity.'}
    d=capacity_rows.copy()
    if not {'POD','DEMAND_TEU','MC_PER_TEU'}.issubset(d.columns):
        return {'status':'unavailable','reason':'Missing POD demand scenario fields.'}
    d=d[d.POD.astype(str).isin(ports[origin+1:])].copy()
    if d.empty:return {'status':'unavailable','reason':'No downstream POD demand scenario.'}
    if d.POD.duplicated().any():return {'status':'unavailable','reason':'Duplicate POD scenario rows.'}
    d['LEGS']=[','.join(legs[:ports.index(str(p))-origin]) for p in d.POD]
    if not all(math.isfinite(float(v)) for v in d.DEMAND_TEU) or not all(math.isfinite(float(v)) for v in d.MC_PER_TEU):
        return {'status':'unavailable','reason':'Non-finite demand or contribution.'}
    if (d.DEMAND_TEU<0).any():return {'status':'unavailable','reason':'Negative demand.'}
    baseline=float(allocate_multileg(d,legs,capacities).TOTAL_MC.sum())
    affected=set(legs[:dest-origin])
    reduced={leg:cap-(quote_teu if leg in affected else 0.) for leg,cap in capacities.items()}
    # Zero capacity is allowed for a fully occupied leg: solve with a small
    # positive bound while forcing all competing rows using it to zero.
    after_d=d.copy()
    if any(v<=0 for v in reduced.values()):
        for i,r in after_d.iterrows():
            if any(reduced[k]<=0 for k in str(r.LEGS).split(',')):
                after_d.at[i,'DEMAND_TEU']=0.
        reduced={k:max(v,1e-8) for k,v in reduced.items()}
    after=float(allocate_multileg(after_d,legs,reduced).TOTAL_MC.sum())
    oc=max(0.,baseline-after)
    return {'status':'ok','opportunity_cost':oc,'quote_mc':float(quote_mc),
            'net_value':float(quote_mc)-oc,'scenario_total_mc':baseline,
            'legs_used':dest-origin,'scenario_rows':len(d),
            'assumptions':'Synthetic POD demand and MC; equal per-leg TEU capacities; no BWA, commitments, or forecast-calibrated POD demand.'}
