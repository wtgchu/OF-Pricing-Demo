"""Research-informed, synthetic booking-arrival simulation and capacity control.

Bid-price control is approximated by scenario-based finite-difference displacement cost.
No assumptions about high-MC cargo arriving later. No market-optimal pricing claim.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Scenario:
    capacity_teu: float = 200.0
    days_to_etd: int = 14
    future_requests: int = 45
    seed: int = 2027
    draws: int = 250
    threshold_usd_teu: float = 60.0
    request_teu_target: float | None = None


def historical_pool(shipments, svc=None, max_rows=12000):
    """Empirical POD/equipment/MC distribution; timing is NOT inferred from lifting."""
    df=shipments.copy()
    if svc is not None:
        matched=df[df['SVC'].astype(str)==str(svc)]
        if len(matched)>=30: df=matched
    df['MC3']=pd.to_numeric(df['MC3'],errors='coerce')
    df['TEU']=pd.to_numeric(df['TEU'],errors='coerce')
    df=df.dropna(subset=['MC3','TEU','POD','CNTR'])
    df=df[(df.TEU>0)&(df.TEU<=80)&np.isfinite(df.MC3)]
    if len(df)<15: raise ValueError('At least 15 historical shipment rows are required')
    # Historical rows provide *composition*, not observed future booking arrivals.
    return df.tail(max_rows)[['POD','CNTR','MC3','TEU']].reset_index(drop=True)


def make_arrivals(pool, cfg, rng):
    """Synthetic time-dependent arrivals, with empirical MC independent of arrival time.
    Time-bin probabilities are explicit demo assumptions, not estimated booking history.
    """
    n=cfg.future_requests
    if cfg.request_teu_target is not None:
        if cfg.request_teu_target < 0: raise ValueError("Remaining demand cannot be negative")
        mean_teu=float(np.where(pool.CNTR.astype(str).str.startswith("20"),1.,2.).mean())
        n=int(rng.poisson(cfg.request_teu_target/max(mean_teu,1e-9)))
    idx=rng.integers(0,len(pool),size=n)
    sample=pool.iloc[idx]
    # Later-day request probability modestly increases, but MC is not ordered by time.
    days=rng.choice(np.arange(cfg.days_to_etd,0,-1),size=len(sample),replace=True,
                    p=np.linspace(.65,1.35,cfg.days_to_etd)/np.linspace(.65,1.35,cfg.days_to_etd).sum())
    teufact=np.where(sample.CNTR.astype(str).str.startswith('20'),1.,2.)
    # Single-container booking requests; shipment rows are not individual booking events.
    out=pd.DataFrame({'day':days,'pod':sample.POD.to_numpy(),
                      'teu':teufact,'mc':sample.MC3.to_numpy(dtype=float),
                      'mc_teu':sample.MC3.to_numpy(dtype=float)/teufact})
    return out.sort_values('day',ascending=False,kind='stable').reset_index(drop=True)


def _future_value(arrivals, capacity, threshold, *, mode):
    """Sequential non-displacing booking acceptance, integer containers."""
    left=float(capacity); total=0.;accepted=0.
    for r in arrivals.itertuples(index=False):
        if r.teu>left+1e-9 or r.mc<=0:continue
        if mode=='threshold' and r.mc_teu<threshold:continue
        if mode=='dynamic':
            # Declining protection premium as ETD approaches; transparent heuristic.
            remaining_fraction=max(0.,float(r.day)/max(1.,float(arrivals.day.max())))
            hurdle=threshold*remaining_fraction*(1.-min(1.,max(0.,left/capacity)))
            if r.mc_teu<hurdle:continue
        left-=r.teu;total+=r.mc;accepted+=1
    return total,capacity-left,accepted


def evaluate(pool,cfg,quote_mc,quote_teu,calibration=None):
    """Paired scenarios: force-accept quote vs preserve capacity for future requests.
    Policies are compared on independent holdout random streams; parameters fixed ex ante.
    """
    if cfg.capacity_teu<=0 or cfg.draws<20 or cfg.future_requests<0 or cfg.days_to_etd<1:
        raise ValueError('Invalid scenario parameters')
    if quote_teu<=0 or quote_teu>cfg.capacity_teu:raise ValueError('Quote exceeds capacity')
    rng=np.random.default_rng(cfg.seed)
    values={k:[] for k in ('FCFS','MC3 threshold','Dynamic bid-price proxy')}
    displacement=[];net=[];used=[];request_teu=[]
    for _ in range(cfg.draws):
        if calibration is not None:
            from arrival_calibration import sample_calibrated_arrivals
            arrivals=sample_calibrated_arrivals(pool,cfg,rng,calibration)
        else:
            arrivals=make_arrivals(pool,cfg,rng)
        request_teu.append(float(arrivals.teu.sum()))
        for name,mode in [('FCFS','fcfs'),('MC3 threshold','threshold'),('Dynamic bid-price proxy','dynamic')]:
            earned,_,_=_future_value(arrivals,cfg.capacity_teu,cfg.threshold_usd_teu,mode=mode)
            values[name].append(earned)
            if mode=='dynamic':
                _, occupied, _ = _future_value(arrivals,cfg.capacity_teu,cfg.threshold_usd_teu,mode=mode)
                used.append(occupied)
        # Paired counterfactual on identical arrivals, using the dynamic policy.
        without,_,_=_future_value(arrivals,cfg.capacity_teu,cfg.threshold_usd_teu,mode='dynamic')
        with_quote,_,_=_future_value(arrivals,cfg.capacity_teu-quote_teu,cfg.threshold_usd_teu,mode='dynamic')
        oc=max(0.,without-with_quote)
        displacement.append(oc);net.append(float(quote_mc)-oc)
    rows=[]
    for name,scores in values.items():
        x=np.array(scores)
        tail=x[x<=np.quantile(x,.1)]
        rows.append({'Policy':name,'Expected MC':float(x.mean()),'P10 MC':float(np.quantile(x,.1)),
                     'CVaR10 MC':float(tail.mean())})
    return {'policies':pd.DataFrame(rows),'opportunity_cost':float(np.mean(displacement)),
            'net_value':float(np.mean(net)),'net_p10':float(np.quantile(net,.1)),
            'quote_mc':float(quote_mc),'scenario_count':cfg.draws,
            'expected_requested_teu':float(np.mean(request_teu)),
            'expected_used_teu':float(np.mean(used)),
            'capacity_pressure':float(np.mean(request_teu)/cfg.capacity_teu),
            'capacity_binding_rate':float(np.mean(np.asarray(request_teu)>cfg.capacity_teu)),
            'timing_source':('Historical net-pickup bootstrap and snapshot timing proxy; MC/POD composition from lifting' if calibration is not None else 'Synthetic booking arrivals; MC/POD/equipment sampled from historical lifting composition')}


def calibrate_remaining_demand(bookings, svc, voyage, days_to_etd, *, min_voyages=8):
    """Estimate future *net booking pickup* from completed prior voyages.

    Snapshot-only data cannot recover rejected requests or cancellations, so this
    is a forecast of observed net booking growth, not unconstrained demand.
    Uses a strict ETD cutoff and a same-service historical cohort.
    """
    b=bookings.copy()
    needed={'SVC','VOYAGE','SNAPSHOT_DATE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU'}
    if not needed.issubset(b): raise ValueError('Booking snapshots missing required fields')
    b['SNAPSHOT_DATE']=pd.to_datetime(b.SNAPSHOT_DATE,errors='coerce')
    b['DAYS_TO_ETD']=pd.to_numeric(b.DAYS_TO_ETD,errors='coerce')
    b['BOOKED_TEU']=pd.to_numeric(b.BOOKED_TEU,errors='coerce')
    b['FINAL_TEU']=pd.to_numeric(b.FINAL_TEU,errors='coerce')
    b=b.dropna(subset=['SNAPSHOT_DATE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU'])
    current=b[(b.SVC.astype(str)==str(svc))&(b.VOYAGE.astype(str)==str(voyage))].copy()
    if current.empty: raise ValueError('Voyage not found in booking snapshots')
    current['distance']=(current.DAYS_TO_ETD-days_to_etd).abs()
    row=current.sort_values(['distance','SNAPSHOT_DATE']).iloc[0]
    asof=row.SNAPSHOT_DATE
    current_booked=float(row.BOOKED_TEU)
    hist=b[(b.SVC.astype(str)==str(svc))&(b.VOYAGE.astype(str)!=str(voyage))].copy()
    # For each voyage, final outcome must have become observable strictly before as-of.
    final_dates=hist.assign(ETD=hist.SNAPSHOT_DATE+pd.to_timedelta(hist.DAYS_TO_ETD,unit='D')).groupby('VOYAGE').ETD.max()
    valid=final_dates[final_dates<asof].index
    hist=hist[hist.VOYAGE.isin(valid)].copy()
    hist['distance']=(hist.DAYS_TO_ETD-float(row.DAYS_TO_ETD)).abs()
    hist=hist.sort_values(['VOYAGE','distance','SNAPSHOT_DATE']).drop_duplicates('VOYAGE')
    hist=hist[hist.distance<=7]
    if len(hist)<min_voyages: raise ValueError(f'Only {len(hist)} completed comparable voyages; need {min_voyages}')
    pickup=(hist.FINAL_TEU-hist.BOOKED_TEU).clip(lower=0).to_numpy(dtype=float)
    return {'current_teu':current_booked,'remaining_teu_mean':float(pickup.mean()),
            'remaining_teu_p10':float(np.quantile(pickup,.1)),
            'remaining_teu_p90':float(np.quantile(pickup,.9)),
            'historical_voyages':int(len(hist)),'as_of':str(asof.date()),
            'days_to_etd':int(row.DAYS_TO_ETD),
            'source':'Completed prior voyage booking snapshots (net pickup proxy)'}
