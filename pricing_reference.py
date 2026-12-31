"""Historical OF benchmark and capacity-reference helpers; no price elasticity claims."""
import math
import pandas as pd

def historical_of_reference(shipments, pol, pod, cntr, *, min_voyages=5, lookback_months=24):
    """Tiered, transparently labeled observed OF benchmark; never invent a port-pair rate.

    Reference date is the dataset's latest date, not the selected segment's last date.
    Fallback levels are descriptive *proxies*, not equivalent port-pair quotations.
    """
    required={'POL','POD','CNTR','DATE','VOYAGE','OF','TEU'}
    if not required.issubset(shipments.columns):
        return {'status':'unavailable','reason':'Missing historical shipment columns'}
    d=shipments.copy()
    d['DATE']=pd.to_datetime(d.DATE,errors='coerce')
    d['OF']=pd.to_numeric(d.OF,errors='coerce')
    d['TEU']=pd.to_numeric(d.TEU,errors='coerce')
    d=d.dropna(subset=['DATE','OF','TEU','VOYAGE','POL','POD','CNTR'])
    d=d.loc[(d.TEU>0)&(d.OF>=1)&d.OF.map(math.isfinite)].copy()
    if d.empty:return {'status':'insufficient','reason':'No valid historical observations'}
    end=d.DATE.max()
    d=d.loc[d.DATE>=end-pd.DateOffset(months=lookback_months)]
    d=d.loc[d.CNTR.astype(str).eq(str(cntr))]
    if d.empty:return {'status':'insufficient','reason':'No history for equipment in selected period'}
    pols=d.POL.astype(str).str.upper();pods=d.POD.astype(str).str.upper()
    tiers=[
        ('Exact port pair', (pols==pol)&(pods==pod),False),
        ('Country-pair proxy', (pols.str[:2]==pol[:2])&(pods.str[:2]==pod[:2]),True),
        ('Destination-country proxy',pods.str[:2]==pod[:2],True),
        ('Equipment-wide network proxy',pd.Series(True,index=d.index),True),
    ]
    for name,mask,is_proxy in tiers:
        z=d.loc[mask]
        voyages=int(z.VOYAGE.nunique())
        if voyages<min_voyages:continue
        value=float((z.OF*z.TEU).sum()/z.TEU.sum())
        return {'status':'ok','of':value,'voyages':voyages,'rows':len(z),
                'last_date':end.date().isoformat(),'scope':name,'proxy':is_proxy,
                'method':'TEU-weighted historical OF/CNTR',
                'reason':'Descriptive broader-market proxy; not an observed quote for this exact route' if is_proxy else 'Exact matching history'}
    return {'status':'insufficient','reason':'Insufficient history at all comparison levels'}

def capacity_reference_of(break_even_of, opportunity_cost, containers):
    """OF floor to cover modeled displaced-cargo MC, conditional on acceptance.
    The opportunity cost is for the full requested shipment, not per TEU.
    """
    if not all(math.isfinite(float(v)) for v in (break_even_of,opportunity_cost,containers)):
        raise ValueError('Non-finite input')
    if containers<=0 or opportunity_cost<0:raise ValueError('Invalid quantity or opportunity cost')
    return max(1.,float(break_even_of)+float(opportunity_cost)/float(containers))
