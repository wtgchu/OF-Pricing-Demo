"""Conservative bridge between voyage booking forecasts, allocation and quote contribution.
No price elasticity, no claim of firm vessel availability, and no confidential inputs.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

TEU_FACTORS={'20DC':1.,'40DC':2.,'40HQ':2.,'40HC':2.}

def forecast_voyage(bookings, svc, voyage, days_to_etd, min_history=5):
    """Only use historical final outcomes known before the target snapshot date."""
    d=bookings.copy()
    d['SNAPSHOT_DATE']=pd.to_datetime(d['SNAPSHOT_DATE'])
    current=d[(d.SVC==svc)&(d.VOYAGE==voyage)&(d.DAYS_TO_ETD==days_to_etd)]
    if current.empty: return None
    row=current.sort_values('SNAPSHOT_DATE').iloc[-1]
    prior=d[(d.SVC==svc)&(d.DAYS_TO_ETD==days_to_etd)&(d.VOYAGE!=voyage)&(d.BOOKED_TEU>0)].copy()
    prior=prior[(prior.SNAPSHOT_DATE+pd.to_timedelta(prior.DAYS_TO_ETD,unit='D'))<row.SNAPSHOT_DATE]
    prior=prior.drop_duplicates(['SVC','VOYAGE','DAYS_TO_ETD'],keep='last')
    if len(prior)<min_history: return {'status':'insufficient','n':len(prior),'booked':float(row.BOOKED_TEU),'capacity':float(row.BSA)}
    ratios=(prior.FINAL_TEU/prior.BOOKED_TEU).clip(lower=0)
    upper=float(ratios.quantile(.95))
    ratios=ratios.clip(upper=upper)
    return {'status':'ok','n':len(prior),'booked':float(row.BOOKED_TEU),'capacity':float(row.BSA),
        'forecast':float(row.BOOKED_TEU*ratios.median()),'p10':float(row.BOOKED_TEU*ratios.quantile(.1)),
        'p90':float(row.BOOKED_TEU*ratios.quantile(.9)),'ratio':float(ratios.median())}

def optimize_capacity(demand, capacity, *, mc_override=None):
    """Compare an explicit input-order FCFS proxy to continuous LP on the same inputs."""
    if not np.isfinite(capacity) or capacity<=0: raise ValueError('Capacity must be positive')
    d=demand[['POD','DEMAND_TEU','MC_PER_TEU']].copy().reset_index(drop=True)
    for col in ('DEMAND_TEU','MC_PER_TEU'):
        d[col]=pd.to_numeric(d[col],errors='raise')
        if not np.isfinite(d[col]).all():raise ValueError('Non-finite scenario data')
    if (d.DEMAND_TEU<0).any():raise ValueError('Negative demand')
    if mc_override is not None:
        pod,mc=mc_override
        d.loc[d.POD==pod,'MC_PER_TEU']=float(mc)
    remaining=float(capacity);baseline=[]
    for r in d.itertuples():
        accepted=min(remaining,float(r.DEMAND_TEU)) if r.MC_PER_TEU>0 else 0.
        baseline.append(accepted);remaining-=accepted
    d['BASELINE_TEU']=baseline
    result=linprog(-d.MC_PER_TEU.to_numpy(float),A_ub=np.ones((1,len(d))),b_ub=[capacity],bounds=[(0,float(x)) for x in d.DEMAND_TEU],method='highs')
    if not result.success:raise ValueError(result.message)
    d['OPTIMIZED_TEU']=np.maximum(0,result.x)
    d['BASELINE_MC']=d.BASELINE_TEU*d.MC_PER_TEU
    d['OPTIMIZED_MC']=d.OPTIMIZED_TEU*d.MC_PER_TEU
    return d

def quote_opportunity_test(demand, capacity, pod, additional_teu, quote_mc_per_cntr, teu_per_cntr):
    """Re-solve with a firm additional booking; opportunity cost is loss in best other-cargo MC.
    This scenario treats additional booking as incremental to modeled demand, not replacing an existing booking.
    """
    if additional_teu<=0 or teu_per_cntr<=0:raise ValueError('Quantity must be positive')
    base=optimize_capacity(demand,capacity)
    if additional_teu>capacity:return {'status':'exceeds_capacity'}
    remainder=optimize_capacity(demand,capacity-additional_teu) if capacity>additional_teu else None
    other_base=float(base.OPTIMIZED_MC.sum())
    other_after=float(remainder.OPTIMIZED_MC.sum()) if remainder is not None else 0.
    opportunity=other_base-other_after
    quote_mc=float(quote_mc_per_cntr)*additional_teu/teu_per_cntr
    return {'status':'ok','opportunity_cost':opportunity,'quote_mc':quote_mc,'net_value':quote_mc-opportunity,
            'baseline_optimized_mc':other_base,'with_booking_total_mc':other_after+quote_mc,
            'caveat':'Scenario-only: demand, timing, space, weight, contracts and customer acceptance not validated.'}


def forecast_pod_scenarios(bookings, shipments, capacity_rows, svc, voyage, days_to_etd, *, min_history=5, history_months=12):
    """Convert a voyage pickup forecast into POD-level *scenario* estimates.

    Shares use ONLY earlier dated historical lifted cargo for this service; no claim
    that these shares estimate unconstrained POD demand. Keep capacity MC as the
    scenario input, not an observed future quote price.
    """
    forecast=forecast_voyage(bookings,svc,voyage,days_to_etd,min_history=min_history)
    if not forecast or forecast.get('status')!='ok':
        return {'status':'insufficient','forecast':forecast}
    b=bookings.copy()
    b['SNAPSHOT_DATE']=pd.to_datetime(b['SNAPSHOT_DATE'],errors='coerce')
    target=b[(b.SVC==svc)&(b.VOYAGE==voyage)&(b.DAYS_TO_ETD==days_to_etd)]
    if target.empty:return {'status':'insufficient','forecast':forecast}
    asof=target.SNAPSHOT_DATE.max()
    s=shipments.copy()
    s['DATE']=pd.to_datetime(s['DATE'],errors='coerce')
    s['TEU']=pd.to_numeric(s['TEU'],errors='coerce')
    # DATE must represent a completed historical voyage/lifting period, not an
    # as-yet-unfinished booking snapshot. Exclude target voyage explicitly.
    s=s[(s.SVC==svc)&(s.VOYAGE!=voyage)&(s.DATE<asof)&(s.DATE>=asof-pd.DateOffset(months=history_months))&(s.TEU>0)]
    eligible=capacity_rows[(capacity_rows.SVC==svc)&(capacity_rows.VOYAGE==voyage)].copy()
    if eligible.empty or s.empty:return {'status':'insufficient_shares','forecast':forecast}
    pods=eligible.POD.astype(str).unique()
    s=s[s.POD.isin(pods)]
    if s.empty:return {'status':'insufficient_shares','forecast':forecast}
    counts=s.groupby('POD').VOYAGE.nunique()
    if counts.sum()<min_history:return {'status':'insufficient_shares','forecast':forecast}
    weights=s.groupby('POD').TEU.sum().reindex(pods,fill_value=0).astype(float)
    if weights.sum()<=0:return {'status':'insufficient_shares','forecast':forecast}
    weights=weights/weights.sum()
    result=eligible[['POD','DEMAND_TEU','MC_PER_TEU']].copy()
    result['HISTORICAL_SHARE']=result.POD.map(weights).fillna(0.)
    result['DEMAND_TEU']=result.HISTORICAL_SHARE*float(forecast['forecast'])
    result['P10_TEU']=result.HISTORICAL_SHARE*float(forecast['p10'])
    result['P90_TEU']=result.HISTORICAL_SHARE*float(forecast['p90'])
    return {'status':'ok','forecast':forecast,'scenario':result,'asof':asof,'history_rows':len(s),'historical_voyages':int(s.VOYAGE.nunique()),'uncovered_pods':int((result.HISTORICAL_SHARE==0).sum())}


def compare_forecast_allocation(scenario,capacity):
    """Use the exact same POD demand and MC inputs for baseline and LP."""
    allocated=optimize_capacity(scenario,capacity)
    return {'rows':allocated,'baseline_mc':float(allocated.BASELINE_MC.sum()),
            'optimized_mc':float(allocated.OPTIMIZED_MC.sum()),
            'uplift':float(allocated.OPTIMIZED_MC.sum()-allocated.BASELINE_MC.sum())}


# V4: historical-share forecast validation and connected risk analysis.
def backtest_pod_share(shipments, svc, *, history_months=12, min_prior_voyages=5):
    """Walk-forward POD share prediction against *lifted* TEU on completed voyages.
    Evaluates mix allocation, not true demand, price response, or unconstrained bookings.
    """
    s=shipments.copy()
    s['DATE']=pd.to_datetime(s.DATE,errors='coerce')
    s['TEU']=pd.to_numeric(s.TEU,errors='coerce')
    s=s[(s.SVC==svc)&s.DATE.notna()&(s.TEU>0)].copy()
    if s.empty:return {'status':'insufficient','rows':pd.DataFrame()}
    v=s.groupby(['VOYAGE','DATE','POD'],as_index=False).TEU.sum()
    voyages=v.groupby('VOYAGE',as_index=False).DATE.min().sort_values(['DATE','VOYAGE'])
    rows=[]
    for r in voyages.itertuples(index=False):
        cutoff=r.DATE
        past=v[(v.DATE<cutoff)&(v.DATE>=cutoff-pd.DateOffset(months=history_months))]
        if past.VOYAGE.nunique()<min_prior_voyages:continue
        actual=v[v.VOYAGE==r.VOYAGE].groupby('POD').TEU.sum()
        total=float(actual.sum())
        shares=past.groupby('POD').TEU.sum();shares=shares/shares.sum()
        for pod in sorted(set(actual.index)|set(shares.index)):
            rows.append({'VOYAGE':r.VOYAGE,'DATE':cutoff,'POD':pod,'ACTUAL_TEU':float(actual.get(pod,0)),
                         'PREDICTED_TEU':total*float(shares.get(pod,0)),'TOTAL_ACTUAL_TEU':total})
    out=pd.DataFrame(rows)
    if out.empty:return {'status':'insufficient','rows':out}
    err=(out.PREDICTED_TEU-out.ACTUAL_TEU)
    return {'status':'ok','rows':out,'n_voyages':out.VOYAGE.nunique(),
            'wape':float(err.abs().sum()/out.ACTUAL_TEU.sum()) if out.ACTUAL_TEU.sum()>0 else float('nan'),
            'bias':float(err.sum()/out.ACTUAL_TEU.sum()) if out.ACTUAL_TEU.sum()>0 else float('nan'),
            'mae':float(err.abs().mean()),
            'warning':'Uses actual total lifting as an oracle to isolate POD share error. Not an end-to-end booking forecast backtest.'}


def build_rotation_paths(demand, origin, rotation):
    """Explicit user-provided rotation, no arbitrary alternating leg assignment."""
    ports=[p.strip().upper() for p in rotation.split('>') if p.strip()]
    if len(ports)<2 or len(set(ports))!=len(ports):raise ValueError('Rotation requires at least two unique ports')
    if ports[0]!=origin.upper():raise ValueError('Rotation must start at selected POL')
    if len(ports)>30:raise ValueError('Rotation exceeds 30 ports')
    legs=[f'{ports[i]}>{ports[i+1]}' for i in range(len(ports)-1)]
    out=demand.copy().reset_index(drop=True)
    if not set(out.POD.astype(str).str.upper()).issubset(set(ports[1:])):raise ValueError('All scenario PODs must appear after POL in rotation')
    out['LEGS']=[','.join(legs[:ports.index(str(pod).upper())]) for pod in out.POD]
    return out,legs


def simulate_pod_allocation(scenario,capacity,*,draws=1000,seed=42,spread=.20,rotation_paths=None,leg_capacity=None,leg_weight=None):
    """Common random POD demand scenarios for FCFS baseline vs LP.
    Independent lognormal multipliers are a transparent stress assumption, not fitted uncertainty.
    """
    if not 100<=draws<=20000:raise ValueError('Draws out of bounds')
    if not 0<=spread<=1:raise ValueError('Spread must be between 0 and 1')
    if capacity<=0:raise ValueError('Capacity must be positive')
    d=scenario[['POD','DEMAND_TEU','MC_PER_TEU']].copy().reset_index(drop=True)
    if d.empty or d.POD.duplicated().any():raise ValueError('Require unique POD rows')
    for col in ('DEMAND_TEU','MC_PER_TEU'):
        d[col]=pd.to_numeric(d[col],errors='raise')
    if not np.isfinite(d[['DEMAND_TEU','MC_PER_TEU']].to_numpy()).all() or (d.DEMAND_TEU<0).any():raise ValueError('Invalid scenario values')
    rng=np.random.default_rng(seed);rows=[]
    for i in range(draws):
        factors=np.exp(rng.normal(-.5*np.log1p(spread**2),np.sqrt(np.log1p(spread**2)),len(d))) if spread else np.ones(len(d))
        sample=d.copy();sample['DEMAND_TEU']=sample.DEMAND_TEU.to_numpy()*factors
        if rotation_paths is None:
            comp=optimize_capacity(sample,capacity)
            baseline=float(comp.BASELINE_MC.sum());optimized=float(comp.OPTIMIZED_MC.sum())
        else:
            sample['LEGS']=rotation_paths.LEGS.to_numpy()
            sample['TON_PER_TEU']=rotation_paths.TON_PER_TEU.to_numpy()
            optimized=float(__import__('engine').allocate_multileg(sample,list(leg_capacity),leg_capacity,leg_weight).TOTAL_MC.sum())
            remaining=dict(leg_capacity)
            remaining_weight=dict(leg_weight) if leg_weight is not None else None
            baseline=0.
            for r in sample.itertuples(index=False):
                if r.MC_PER_TEU<=0:continue
                used=r.LEGS.split(',')
                q=min([r.DEMAND_TEU]+[remaining[x] for x in used])
                if remaining_weight is not None and r.TON_PER_TEU>0:
                    q=min(q,*[remaining_weight[x]/r.TON_PER_TEU for x in used])
                q=max(0.,q);baseline+=q*r.MC_PER_TEU
                for leg in used:
                    remaining[leg]-=q
                    if remaining_weight is not None:remaining_weight[leg]-=q*r.TON_PER_TEU
        rows.append({'DRAW':i,'BASELINE_MC':baseline,'OPTIMIZED_MC':optimized,'UPLIFT':optimized-baseline})
    out=pd.DataFrame(rows)
    return {'rows':out,'expected_baseline':float(out.BASELINE_MC.mean()),'expected_optimized':float(out.OPTIMIZED_MC.mean()),
            'expected_uplift':float(out.UPLIFT.mean()),'p10_optimized':float(out.OPTIMIZED_MC.quantile(.1)),
            'p90_optimized':float(out.OPTIMIZED_MC.quantile(.9))}


# V5: leakage-aware, service-level POD mix model selection.
def _pod_mix(past, pods, method):
    """Historical-only shares; shrink short-window mix toward longer-run mix."""
    base=past.groupby('POD').TEU.sum().reindex(pods,fill_value=0.).astype(float)
    if base.sum()<=0: return None
    base=base/base.sum()
    if method=='12M share':return base
    latest=past.DATE.max()
    recent=past[past.DATE>=latest-pd.DateOffset(months=3)].groupby('POD').TEU.sum().reindex(pods,fill_value=0.).astype(float)
    if recent.sum()<=0:return base
    recent=recent/recent.sum()
    if method=='3M share':return recent
    if method=='Blended 3M/12M':return .35*recent+.65*base
    raise ValueError('Unknown POD mix model')

def validate_pod_models(shipments,svc,*,history_months=12,min_prior_voyages=5):
    """Chronological voyage holdout with identical folds across all candidate models.
    Oracle actual total isolates POD mix accuracy, not full forecast accuracy.
    """
    s=shipments.copy()
    s['DATE']=pd.to_datetime(s.DATE,errors='coerce');s['TEU']=pd.to_numeric(s.TEU,errors='coerce')
    s=s[(s.SVC==svc)&s.DATE.notna()&(s.TEU>0)].copy()
    if s.empty:return {'status':'insufficient','scores':pd.DataFrame(),'predictions':pd.DataFrame()}
    v=s.groupby(['VOYAGE','DATE','POD'],as_index=False).TEU.sum()
    voyages=v.groupby('VOYAGE',as_index=False).DATE.min().sort_values(['DATE','VOYAGE'])
    models=['12M share','3M share','Blended 3M/12M']
    rows=[]
    for r in voyages.itertuples(index=False):
        cutoff=r.DATE
        past=v[(v.DATE<cutoff)&(v.DATE>=cutoff-pd.DateOffset(months=history_months))]
        if past.VOYAGE.nunique()<min_prior_voyages:continue
        actual=v[v.VOYAGE==r.VOYAGE].groupby('POD').TEU.sum()
        pods=sorted(set(actual.index)|set(past.POD))
        total=float(actual.sum())
        if total<=0:continue
        for method in models:
            shares=_pod_mix(past,pods,method)
            if shares is None:continue
            for pod in pods:
                rows.append({'VOYAGE':r.VOYAGE,'DATE':cutoff,'MODEL':method,'POD':pod,'ACTUAL_TEU':float(actual.get(pod,0.)),'PREDICTED_TEU':total*float(shares[pod])})
    pred=pd.DataFrame(rows)
    if pred.empty:return {'status':'insufficient','scores':pd.DataFrame(),'predictions':pred}
    scores=[]
    for method,g in pred.groupby('MODEL'):
        err=g.PREDICTED_TEU-g.ACTUAL_TEU
        scores.append({'Model':method,'Voyages':int(g.VOYAGE.nunique()),'WAPE':float(err.abs().sum()/g.ACTUAL_TEU.sum()),'MAE_TEU':float(err.abs().mean()),'Bias_TEU':float(err.mean())})
    scores=pd.DataFrame(scores).sort_values(['WAPE','Model']).reset_index(drop=True)
    return {'status':'ok','scores':scores,'predictions':pred,'best_model':str(scores.iloc[0]['Model']),'n_voyages':int(pred.VOYAGE.nunique()),'warning':'POD mix only: actual final voyage TEU is supplied to isolate share error. No price elasticity or uncensored demand is estimated.'}

def forecast_pod_selected(bookings,shipments,capacity_rows,svc,voyage,days_to_etd,*,model='Blended 3M/12M',min_history=5,history_months=12):
    """As-of-safe voyage pickup forecast times selected historical POD shares."""
    fc=forecast_voyage(bookings,svc,voyage,days_to_etd,min_history=min_history)
    if not fc or fc.get('status')!='ok':return {'status':'insufficient','forecast':fc}
    b=bookings.copy();b['SNAPSHOT_DATE']=pd.to_datetime(b.SNAPSHOT_DATE)
    t=b[(b.SVC==svc)&(b.VOYAGE==voyage)&(b.DAYS_TO_ETD==days_to_etd)]
    if t.empty:return {'status':'insufficient','forecast':fc}
    asof=t.SNAPSHOT_DATE.max()
    s=shipments.copy();s['DATE']=pd.to_datetime(s.DATE,errors='coerce');s['TEU']=pd.to_numeric(s.TEU,errors='coerce')
    s=s[(s.SVC==svc)&(s.VOYAGE!=voyage)&(s.DATE<asof)&(s.DATE>=asof-pd.DateOffset(months=history_months))&(s.TEU>0)]
    eligible=capacity_rows[(capacity_rows.SVC==svc)&(capacity_rows.VOYAGE==voyage)].copy()
    if eligible.empty or s.VOYAGE.nunique()<min_history:return {'status':'insufficient_shares','forecast':fc}
    pods=eligible.POD.astype(str).unique().tolist();s=s[s.POD.isin(pods)]
    shares=_pod_mix(s,pods,model) if not s.empty else None
    if shares is None:return {'status':'insufficient_shares','forecast':fc}
    out=eligible[['POD','DEMAND_TEU','MC_PER_TEU']].copy()
    out['HISTORICAL_SHARE']=out.POD.map(shares).fillna(0.)
    for col,source in [('DEMAND_TEU','forecast'),('P10_TEU','p10'),('P90_TEU','p90')]:out[col]=out.HISTORICAL_SHARE*float(fc[source])
    return {'status':'ok','forecast':fc,'scenario':out,'model':model,'historical_voyages':int(s.VOYAGE.nunique()),'uncovered_pods':int((out.HISTORICAL_SHARE==0).sum())}

def advisory_gate(validation,*,max_wape=.40,min_voyages=20):
    """Suppress automated numerical capacity-based rate thresholds when POD mix quality is poor."""
    if not validation or validation.get('status')!='ok':return {'status':'blocked','reason':'POD forecast validation unavailable'}
    if validation['n_voyages']<min_voyages:return {'status':'blocked','reason':'Too few historical validation voyages'}
    best=validation['scores'].iloc[0]
    if not np.isfinite(best.WAPE) or best.WAPE>max_wape:return {'status':'blocked','reason':f'POD mix WAPE {best.WAPE:.1%} exceeds demo quality threshold {max_wape:.0%}'}
    return {'status':'eligible','model':validation['best_model'],'wape':float(best.WAPE),'reason':'Scenario advisory only; not a market-optimal OF'}
