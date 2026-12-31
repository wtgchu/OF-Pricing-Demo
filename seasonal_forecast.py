"""Time-safe seasonal net booking pickup for synthetic intra-Asia voyages.

Holiday effects are learnable groupings, not hardcoded demand multipliers.
Final booking is not unconstrained demand or final lifting.
"""
import numpy as np
import pandas as pd

CNY={2024:'2024-02-10',2025:'2025-01-29',2026:'2026-02-17',2027:'2027-02-06'}

def season_group(etd):
    dt=pd.Timestamp(etd)
    if dt.year in CNY:
        d=(dt-pd.Timestamp(CNY[dt.year])).days
        if -21<=d<=-8:return 'Pre-CNY'
        if -7<=d<=7:return 'CNY week'
        if 8<=d<=21:return 'Post-CNY'
    return 'Other'

def _frame(bookings,svc,days):
    b=bookings.loc[(bookings.SVC.astype(str)==str(svc)) & (pd.to_numeric(bookings.DAYS_TO_ETD,errors='coerce')==int(days))].copy()
    if b.empty:return b
    b['SNAPSHOT_DATE']=pd.to_datetime(b.SNAPSHOT_DATE,errors='coerce')
    b['ETD']=b.SNAPSHOT_DATE+pd.to_timedelta(int(days),unit='D')
    b['FINAL_TEU']=pd.to_numeric(b.FINAL_TEU,errors='coerce')
    b['BOOKED_TEU']=pd.to_numeric(b.BOOKED_TEU,errors='coerce')
    b=b.dropna(subset=['SNAPSHOT_DATE','FINAL_TEU','BOOKED_TEU'])
    b=b.sort_values('SNAPSHOT_DATE').drop_duplicates('VOYAGE',keep='first')
    b['PICKUP']=b.FINAL_TEU-b.BOOKED_TEU
    b['SEASON']=b.ETD.map(season_group)
    return b.sort_values(['SNAPSHOT_DATE','VOYAGE']).reset_index(drop=True)

def predict(bookings,svc,days,current,asof,target_etd=None,min_history=12):
    """Train only on voyages with ETD strictly before the prediction as-of date.
    Shrink seasonal mean toward global mean when seasonal sample is small.
    """
    hist=_frame(bookings,svc,days)
    asof=pd.Timestamp(asof)
    hist=hist[hist.ETD<asof]
    if len(hist)<min_history:return None
    if target_etd is None:target_etd=asof+pd.Timedelta(days=int(days))
    season=season_group(target_etd)
    all_pickup=hist.PICKUP.to_numpy(float)
    local=hist.loc[hist.SEASON==season,'PICKUP'].to_numpy(float)
    # Shrinkage prior strength = 8 completed voyages, not a universal industry parameter.
    w=len(local)/(len(local)+8)
    baseline=float(np.mean(all_pickup))
    seasonal=float(w*np.mean(local)+(1-w)*baseline) if len(local) else baseline
    # Recency is captured by rolling 16 completed voyages, with conservative blending.
    recent=float(np.mean(all_pickup[-16:]))
    seasonal=.8*seasonal+.2*recent
    residual=all_pickup-baseline
    return {'forecast':max(0.,float(current)+seasonal),'pickup':seasonal,
            'baseline':max(0.,float(current)+baseline),'n':len(hist),'season_n':len(local),
            'season':season,'p10':max(0.,float(current)+seasonal+float(np.quantile(residual,.1))),
            'p90':max(0.,float(current)+seasonal+float(np.quantile(residual,.9))),
            'asof':str(asof.date()),'method':'Seasonal shrinkage + recent pickup; synthetic validation'}

def backtest(bookings,svc,days,min_history=12):
    b=_frame(bookings,svc,days)
    rows=[]
    for r in b.itertuples(index=False):
        f=predict(bookings,svc,days,r.BOOKED_TEU,r.SNAPSHOT_DATE,r.ETD,min_history)
        if f is None:continue
        rows.append({'voyage':r.VOYAGE,'date':r.SNAPSHOT_DATE,'season':f['season'],
                     'actual':float(r.FINAL_TEU),'seasonal':f['forecast'],'baseline':f['baseline'],
                     'p10':f['p10'],'p90':f['p90']})
    out=pd.DataFrame(rows)
    if out.empty:return {'n':0,'rows':out}
    def metrics(key):
        error=out[key]-out.actual
        return {'mae':float(error.abs().mean()),'wape':float(error.abs().sum()/out.actual.sum()) if out.actual.sum()>0 else np.nan,'bias':float(error.mean())}
    return {'n':len(out),'seasonal':metrics('seasonal'),'baseline':metrics('baseline'),
            'coverage':float(((out.actual>=out.p10)&(out.actual<=out.p90)).mean()),'rows':out}
