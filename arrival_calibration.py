"""Time-safe empirical booking pickup curves from completed voyage snapshots.

Snapshots measure NET booking changes, not individual requests. Synthetic requests
are generated conditional on these curves and must not be labelled observed demand.
"""
import numpy as np
import pandas as pd


def calibrate_pickup_curve(bookings, svc, voyage, days_to_etd, min_voyages=8):
    b=bookings.copy()
    needed={'SVC','VOYAGE','SNAPSHOT_DATE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU'}
    if not needed.issubset(b.columns):
        raise ValueError('Missing booking snapshot fields')
    for c in ('DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU'):
        b[c]=pd.to_numeric(b[c],errors='coerce')
    b['SNAPSHOT_DATE']=pd.to_datetime(b['SNAPSHOT_DATE'],errors='coerce')
    b=b.dropna(subset=['SNAPSHOT_DATE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU'])
    current=b[(b.SVC.astype(str)==str(svc))&(b.VOYAGE.astype(str)==str(voyage))].copy()
    if current.empty: raise ValueError('Selected voyage not found')
    current['distance']=(current.DAYS_TO_ETD-days_to_etd).abs()
    row=current.sort_values(['distance','SNAPSHOT_DATE']).iloc[0]
    asof=row.SNAPSHOT_DATE
    days=int(row.DAYS_TO_ETD)
    hist=b[(b.SVC.astype(str)==str(svc))&(b.VOYAGE.astype(str)!=str(voyage))].copy()
    hist['ETD']=hist.SNAPSHOT_DATE+pd.to_timedelta(hist.DAYS_TO_ETD,unit='D')
    # Exclude every voyage whose outcome is not yet known as of the target snapshot.
    eligible=hist.groupby('VOYAGE').ETD.max()
    hist=hist[hist.VOYAGE.isin(eligible[eligible<asof].index)]
    samples=[]
    for _,g in hist.groupby('VOYAGE'):
        g=g.sort_values('DAYS_TO_ETD',ascending=False)
        near=g.iloc[(g.DAYS_TO_ETD-days).abs().argmin()]
        if abs(float(near.DAYS_TO_ETD)-days)>7: continue
        tail=g[g.DAYS_TO_ETD<=near.DAYS_TO_ETD].sort_values('DAYS_TO_ETD',ascending=False)
        # Positive snapshot increments approximate arrival activity; decreases are
        # net cancellations/amendments, not proof of negative gross demand.
        increments=np.maximum(0.,np.diff(tail.BOOKED_TEU.to_numpy(dtype=float)))
        weights=np.zeros(days,dtype=float)
        for d,w in zip(tail.DAYS_TO_ETD.to_numpy(dtype=float)[1:],increments):
            idx=int(np.clip(round(d),0,days-1))
            weights[idx]+=w
        net=max(0.,float(near.FINAL_TEU-near.BOOKED_TEU))
        samples.append((net,weights))
    if len(samples)<min_voyages:
        raise ValueError(f'Only {len(samples)} completed comparable voyages; need {min_voyages}')
    pickup=np.array([x[0] for x in samples])
    total_weights=np.sum([x[1] for x in samples],axis=0)
    if total_weights.sum()==0:
        day_prob=np.ones(days)/days
    else:
        day_prob=total_weights/total_weights.sum()
    return {'pickup_samples':pickup,'day_prob':day_prob,'mean':float(pickup.mean()),
            'p10':float(np.quantile(pickup,.1)),'p90':float(np.quantile(pickup,.9)),
            'sample_count':len(samples),'as_of':str(asof.date()),
            'days_to_etd':days,'current_teu':float(row.BOOKED_TEU),
            'source':'Completed historical voyage snapshots; net pickup and timing proxy'}


def sample_calibrated_arrivals(pool,cfg,rng,calibration):
    """Bootstrap historical remaining net pickup, allocate synthetic container requests.

    Net pickup is not unconstrained demand. POD/MC composition is separately sampled
    from historical lifting, not reconstructed booking events.
    """
    remaining=float(rng.choice(calibration['pickup_samples']))
    if remaining<=0:
        return pd.DataFrame(columns=['day','pod','teu','mc','mc_teu'])
    # Construct requests to approximately match the sampled remaining TEU.
    rows=[];filled=0.
    while filled+1<=remaining and len(rows)<10000:
        r=pool.iloc[int(rng.integers(0,len(pool)))]
        teu=1. if str(r.CNTR).startswith('20') else 2.
        if filled+teu>remaining+1e-9:
            candidates=pool[pool.CNTR.astype(str).str.startswith('20')]
            if candidates.empty: break
            r=candidates.iloc[int(rng.integers(0,len(candidates)))];teu=1.
        day=int(rng.choice(np.arange(len(calibration['day_prob'])),p=calibration['day_prob']))+1
        mc=float(r.MC3)
        rows.append((day,str(r.POD),teu,mc,mc/teu));filled+=teu
    return pd.DataFrame(rows,columns=['day','pod','teu','mc','mc_teu']).sort_values('day',ascending=False,kind='stable').reset_index(drop=True)


def backtest_pickup(bookings, svc, days_to_etd=14, min_voyages=8, max_cases=120):
    """Strict as-of rolling evaluation of remaining net pickup (no future labels)."""
    b=bookings[bookings.SVC.astype(str)==str(svc)].copy()
    b['SNAPSHOT_DATE']=pd.to_datetime(b.SNAPSHOT_DATE,errors='coerce')
    b=b.dropna(subset=['SNAPSHOT_DATE']).sort_values('SNAPSHOT_DATE')
    candidates=b.assign(distance=(pd.to_numeric(b.DAYS_TO_ETD,errors='coerce')-days_to_etd).abs())
    candidates=candidates.sort_values(['VOYAGE','distance','SNAPSHOT_DATE']).drop_duplicates('VOYAGE').sort_values('SNAPSHOT_DATE')
    out=[]
    for r in candidates.tail(max_cases).itertuples(index=False):
        try:
            fit=calibrate_pickup_curve(b,svc,r.VOYAGE,days_to_etd,min_voyages=min_voyages)
        except ValueError:continue
        actual=max(0.,float(r.FINAL_TEU)-float(r.BOOKED_TEU))
        out.append({'VOYAGE':r.VOYAGE,'AS_OF':fit['as_of'],'ACTUAL_PICKUP':actual,
                    'FORECAST_PICKUP':fit['mean'],'SAMPLES':fit['sample_count']})
    frame=pd.DataFrame(out)
    if frame.empty:return {'n':0,'status':'insufficient','rows':frame}
    ae=(frame.ACTUAL_PICKUP-frame.FORECAST_PICKUP).abs()
    denom=frame.ACTUAL_PICKUP.sum()
    return {'n':len(frame),'status':'evaluated', 'mae':float(ae.mean()),
            'wape':float(ae.sum()/denom) if denom>0 else None,
            'bias_teu':float((frame.FORECAST_PICKUP-frame.ACTUAL_PICKUP).mean()),
            'rows':frame}
