import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm

REQUIRED = {
 'rates': ['POL','POD','CNTR','VC','EQI','TARGET_MARGIN'],
 'shipments': ['DATE','SVC','VOYAGE','POL','POD','CUSTOMER','CNTR','TEU','OF','MC3'],
 'bookings': ['SNAPSHOT_DATE','SVC','VOYAGE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU','BSA'],
 'capacity': ['SVC','VOYAGE','POD','DEMAND_TEU','MC_PER_TEU','BSA_TEU'],
 'eqi': ['PERIOD','POL','POD','CNTR','EQI'],
}
NUMERIC={'rates':['VC','EQI','TARGET_MARGIN'],'shipments':['TEU','OF','MC3'],'bookings':['DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU','BSA'],'capacity':['DEMAND_TEU','MC_PER_TEU','BSA_TEU'],'eqi':['EQI']}

def validate(kind, df):
    df=df.copy(); df.columns=df.columns.astype(str).str.strip().str.upper()
    missing=[x for x in REQUIRED[kind] if x not in df]
    if missing: raise ValueError(f'{kind}: missing columns: {", ".join(missing)}')
    for col in NUMERIC[kind]:
        df[col]=pd.to_numeric(df[col],errors='coerce')
        if df[col].isna().any(): raise ValueError(f'{kind}: invalid or blank numeric values in {col}')
    for col in ('DATE','SNAPSHOT_DATE'):
        if col in df:
            df[col]=pd.to_datetime(df[col],errors='coerce')
            if df[col].isna().any(): raise ValueError(f'{kind}: invalid dates in {col}')
    for col in REQUIRED[kind]:
        if col not in NUMERIC[kind] and col not in ('DATE','SNAPSHOT_DATE'):
            if df[col].isna().any() or df[col].astype(str).str.strip().eq('').any():
                raise ValueError(f'{kind}: missing values in {col}')
    if kind=='rates' and (df.VC<0).any(): raise ValueError('VC must be nonnegative; EQI may be signed')
    if kind=='rates' and ((df.TARGET_MARGIN<0)|(df.TARGET_MARGIN>=1)).any(): raise ValueError('TARGET_MARGIN must be a fraction between 0 and 1')
    for col in ('TEU','BOOKED_TEU','FINAL_TEU','BSA','DEMAND_TEU','BSA_TEU'):
        if col in df and (df[col]<0).any(): raise ValueError(f'{col} cannot be negative')
    if kind=='bookings' and df.duplicated(['SVC','VOYAGE','DAYS_TO_ETD']).any():
        raise ValueError('bookings: duplicate SVC/VOYAGE/DAYS_TO_ETD; keep one verified observation per voyage and lead time')
    if kind=='capacity':
        if df.groupby(['SVC','VOYAGE']).BSA_TEU.nunique().gt(1).any():
            raise ValueError('capacity: BSA_TEU must be consistent within each service/voyage')
        if df.duplicated(['SVC','VOYAGE','POD']).any():
            raise ValueError('capacity: duplicate service/voyage/POD')
    if kind=='rates' and df.duplicated(['POL','POD','CNTR']).any():
        raise ValueError('rates: duplicate POL/POD/CNTR')
    if kind=='eqi' and df.duplicated(['PERIOD','POL','POD','CNTR']).any():
        raise ValueError('eqi: duplicate period/POL/POD/CNTR')
    return df

def price(row, of, extra=0):
    cost=float(row.VC+row.EQI+extra)
    mc=float(of-cost)
    floor=cost/(1-float(row.TARGET_MARGIN))
    return {'cost':cost,'mc':mc,'floor':floor,'margin':mc/of if of>0 else np.nan}

# Public, generic rate-structure engine. Charges are modeled as commercial
# pass-through amounts; cost-side treatment is explicit and independent.
CHARGE_CODES = ['BK','ODOC','DDOC','OTHC','DTHC']
RATE_STRUCTURES = {'BK Inclusive': {'BK'}, 'Custom': set()}


def rate_structure_quote(of, costs, charge_amounts, included, extra_cost=0, target_margin=0.2, *, containers=1, bl_count=1):
    """Generic shipment-level quote engine with independent charge units.

    of: quoted ocean freight per container; costs/extra_cost: operating costs per container.
    charge_amounts: {code: number} (legacy per-container) or
      {code: {'amount': number, 'basis': 'Per CNTR'|'Per BL', 'cost': number}}.
    Each charge's cost is in the SAME unit as its amount. It need not equal revenue.
    Return both shipment totals and normalized per-container indicators.
    """
    import math
    vals=[of,extra_cost,target_margin,containers,bl_count,*costs.values()]
    if any(not math.isfinite(float(v)) for v in vals): raise ValueError('Non-finite quote inputs')
    if of<0 or extra_cost<0 or not 0<=target_margin<1 or containers<=0 or bl_count<=0:
        raise ValueError('Invalid quote inputs, containers and BL count must be positive')
    if any(float(v)<0 for k,v in costs.items() if k != 'EQI'):raise ValueError('Only EQI may be negative')
    included=set(included)
    if not included.issubset(charge_amounts):raise ValueError('Unknown included charge')
    lines=[]
    for code,entry in charge_amounts.items():
        if isinstance(entry,dict):
            amount=float(entry['amount']);basis=entry['basis'];unit_cost=float(entry.get('cost',amount))
        else:amount=float(entry);basis='Per CNTR';unit_cost=amount
        if basis not in ('Per CNTR','Per BL') or any(not math.isfinite(v) or v<0 for v in (amount,unit_cost)):
            raise ValueError('Invalid surcharge basis, amount or cost')
        qty=float(containers if basis=='Per CNTR' else bl_count)
        lines.append({'Charge':code,'Basis':basis,'Rate':amount,'Cost Rate':unit_cost,'Quantity':qty,
                      'Charge Total':amount*qty,'Cost Total':unit_cost*qty,
                      'Treatment':'Included in OF' if code in included else 'Subject to'})
    included_total=sum(x['Charge Total'] for x in lines if x['Charge'] in included)
    subject_total=sum(x['Charge Total'] for x in lines if x['Charge'] not in included)
    base_cost=(sum(float(v) for v in costs.values())+extra_cost)*containers
    total_cost=base_cost+sum(x['Cost Total'] for x in lines)
    total_revenue=float(of)*containers+subject_total
    mc=total_revenue-total_cost
    # OF floor is per container. Excluded fees can have a margin if charge != cost.
    floor=(total_cost-subject_total)/containers
    # Target margin on TOTAL revenue, including subject-to charges.
    target_of=(total_cost/(1-target_margin)-subject_total)/containers
    subject={x['Charge']:x['Charge Total'] for x in lines if x['Charge'] not in included and x['Charge Total']>0}
    return {'included':sorted(included),'subject_to':subject,'included_total':included_total,
            'subject_total':subject_total,'base_cost':base_cost,'total_cost':total_cost,
            'total_revenue':total_revenue,'mc':mc,'mc_per_cntr':mc/containers,
            'margin':mc/total_revenue if total_revenue else np.nan,
            'break_even_of':max(0.,floor),'target_of':max(0.,target_of),
            'raw_break_even_of':floor,'raw_target_of':target_of,
            'containers':containers,'bl_count':bl_count,'charge_lines':lines}

def booking_forecast(df, service, days, current):
    d=df[(df.SVC==service)&(df.DAYS_TO_ETD==days)&(df.BOOKED_TEU>0)].copy()
    d['ratio']=d.FINAL_TEU/d.BOOKED_TEU
    d=d[np.isfinite(d.ratio)]
    if len(d)<3: return None
    ratios=d.ratio.clip(lower=0,upper=d.ratio.quantile(.95))
    return {'n':len(d),'ratio':float(ratios.median()),'prediction':float(current*ratios.median()),'p10':float(current*ratios.quantile(.1)),'p90':float(current*ratios.quantile(.9))}

def backtest_booking(df, service, days):
    d=df[(df.SVC==service)&(df.DAYS_TO_ETD==days)&(df.BOOKED_TEU>0)].copy()
    d=d.drop_duplicates(['SVC','VOYAGE','DAYS_TO_ETD'],keep='last')
    d['SNAPSHOT_DATE']=pd.to_datetime(d.SNAPSHOT_DATE)
    d['OUTCOME_AVAILABLE']=d.SNAPSHOT_DATE+pd.to_timedelta(d.DAYS_TO_ETD,unit='D')
    d=d.sort_values(['SNAPSHOT_DATE','VOYAGE']).reset_index(drop=True)
    errs=[];baseline=[];signed=[];actual=[]
    for row in d.itertuples():
        prior=d[(d.OUTCOME_AVAILABLE<row.SNAPSHOT_DATE)&(d.VOYAGE!=row.VOYAGE)]
        if len(prior)<5:continue
        ratios=(prior.FINAL_TEU/prior.BOOKED_TEU).clip(lower=0)
        ratios=ratios.clip(upper=ratios.quantile(.95))
        pred=float(row.BOOKED_TEU*ratios.median());target=float(row.FINAL_TEU)
        errs.append(abs(pred-target));baseline.append(abs(row.BOOKED_TEU-target));signed.append(pred-target);actual.append(target)
    if not errs:return None
    return {'n':len(errs),'mae':float(np.mean(errs)),'baseline_mae':float(np.mean(baseline)),
        'wape':float(sum(errs)/sum(actual)) if sum(actual)>0 else np.nan,'bias':float(np.mean(signed))}


def lifting_forecast(df, svc, pod, horizon=4):
    d=df[(df.SVC==svc)&(df.POD==pod)].copy()
    if d.empty:return None
    d['month']=d.DATE.dt.to_period('M')
    s=d.groupby('month').TEU.sum().sort_index()
    if len(s)<6:return None
    s=s.asfreq('M',fill_value=0)
    # strictly past-only rolling baseline; no future information leakage
    errors=[]; signed=[]; actual=[]
    for i in range(4,len(s)):
        predicted=float(s.iloc[i-4:i].mean()); observed=float(s.iloc[i])
        errors.append(abs(observed-predicted));signed.append(predicted-observed);actual.append(observed)
    level=float(s.iloc[-4:].mean())
    return {'monthly':s,'forecast':level,'mae':float(np.mean(errors)),'wape':float(sum(errors)/sum(actual)) if sum(actual)>0 else np.nan,'bias':float(np.mean(signed)),'horizon':horizon}

def allocate(d, total_capacity):
    d=d.copy().reset_index(drop=True)
    if d.empty:return None
    if total_capacity<=0:raise ValueError('Capacity must be positive')
    # Negative-contribution cargo is never forced into the allocation.
    result=linprog(-d.MC_PER_TEU.to_numpy(float),A_ub=np.ones((1,len(d))),b_ub=[total_capacity],bounds=[(0,float(v)) for v in d.DEMAND_TEU],method='highs')
    if not result.success:raise ValueError(result.message)
    d['ALLOCATED_TEU']=np.maximum(0,result.x)
    d['TOTAL_MC']=d.ALLOCATED_TEU*d.MC_PER_TEU
    return d

def protect(capacity, low_mc, high_mc, mean, sd):
    if not (capacity>0 and high_mc>low_mc>0 and mean>=0 and sd>=0):raise ValueError('Require capacity > 0, high MC > low MC > 0, and nonnegative demand parameters')
    fractile=1-low_mc/high_mc
    protected=np.clip(mean+norm.ppf(fractile)*sd,0,capacity) if sd else np.clip(mean,0,capacity)
    return {'protected':float(protected),'low_limit':float(capacity-protected),'fractile':fractile}

def _committed_revenue(capacity, low_mc, high_mc, high_demand, protected, low_demand=None):
    """Low bookings accepted first are firm; later high bookings cannot displace them."""
    if not (capacity > 0 and high_mc > low_mc > 0 and 0 <= protected <= capacity):
        raise ValueError('Invalid capacity, contribution or protection level')
    high_demand = np.maximum(0, np.asarray(high_demand, dtype=float))
    if low_demand is None:
        low_demand = np.full_like(high_demand, capacity)
    low_demand = np.maximum(0, np.broadcast_to(np.asarray(low_demand, dtype=float), high_demand.shape))
    accepted_low = np.minimum(low_demand, capacity-protected)
    accepted_high = np.minimum(high_demand, capacity-accepted_low)
    return pd.DataFrame({'high_demand':high_demand,'low_accepted':accepted_low,
        'high_accepted':accepted_high,'unused_teu':capacity-accepted_low-accepted_high,
        'total_mc':low_mc*accepted_low+high_mc*accepted_high})

def simulate(capacity, low_mc, high_mc, mean, sd, protected, runs=4000, seed=19):
    if mean<0 or sd<0 or runs<1:raise ValueError('Invalid demand simulation parameters')
    rng=np.random.default_rng(seed)
    high=np.maximum(0,rng.normal(mean,sd,runs))
    return _committed_revenue(capacity,low_mc,high_mc,high,protected)


def allocation_baseline(d, capacity):
    """First-come row-order benchmark; synthetic row order is not real arrival order."""
    remaining=float(capacity); total=0.0
    for row in d.itertuples():
        taken=min(max(0.,remaining),float(row.DEMAND_TEU))
        total+=taken*float(row.MC_PER_TEU);remaining-=taken
    return total

def compare_protection_policies(capacity,low_mc,high_mc,mean,sd,protected,runs=4000,seed=19):
    """Common random draws for a fair comparison; assumes ample early low fare demand."""
    policies={'No protection':0.,'Model protection':float(protected),'Full protection':float(capacity)}
    rows=[]
    for name,p in policies.items():
        sims=simulate(capacity,low_mc,high_mc,mean,sd,p,runs,seed)
        rows.append({'Policy':name,'Protected TEU':p,'Expected MC':float(sims.total_mc.mean()),
                     'P10 MC':float(sims.total_mc.quantile(.10)), 'P90 MC':float(sims.total_mc.quantile(.90))})
    return pd.DataFrame(rows)


# V8: independently authored generic scenario and validation utilities.
def estimate_high_mc_proxy(shipments, service, threshold, min_periods=6):
    """Historical high-MC lifted TEU by voyage, NOT unconstrained demand."""
    all_voyages=shipments.loc[shipments.SVC==service,'VOYAGE'].dropna().unique()
    if len(all_voyages)<min_periods:return None
    d=shipments[(shipments.SVC==service)&(shipments.MC3>=threshold)]
    vals=d.groupby('VOYAGE').TEU.sum().reindex(all_voyages,fill_value=0).astype(float)
    return {'n':len(vals),'mean':float(vals.mean()),'sd':float(vals.std(ddof=1)),'samples':vals.to_numpy(float)}

def empirical_protection(capacity,low_mc,high_mc,samples):
    if not(capacity>0 and high_mc>low_mc>0):raise ValueError('Invalid capacity/MC')
    x=np.asarray(samples,dtype=float)
    if len(x)<3 or not np.isfinite(x).all() or (x<0).any():raise ValueError('At least three valid demand observations required')
    y=float(np.clip(np.quantile(x,1-low_mc/high_mc),0,capacity))
    return {'protected':y,'low_limit':capacity-y,'n':len(x)}

def simulate_from_samples(capacity,low_mc,high_mc,samples,protected,runs=4000,seed=19):
    x=np.asarray(samples,dtype=float)
    if len(x)<3 or not np.isfinite(x).all() or (x<0).any() or runs<1:raise ValueError('Invalid empirical samples')
    rng=np.random.default_rng(seed)
    return _committed_revenue(capacity,low_mc,high_mc,rng.choice(x,size=runs,replace=True),protected)


def allocate_multileg(d,legs,capacity_by_leg,weight_by_leg=None):
    """Multi-leg LP; demand rows need LEG path as comma-separated names and optional TON_PER_TEU."""
    d=d.copy().reset_index(drop=True)
    if not len(d):raise ValueError('Empty demand')
    if not legs or any(float(capacity_by_leg[k])<=0 for k in legs):raise ValueError('Invalid leg capacity')
    if 'LEGS' not in d:raise ValueError('Missing LEGS path per demand row')
    if d[['DEMAND_TEU','MC_PER_TEU']].isna().any().any() or (d.DEMAND_TEU<0).any():raise ValueError('Invalid demand')
    paths=[set(str(v).split(',')) for v in d.LEGS]
    if any(not path or not path.issubset(set(legs)) for path in paths):raise ValueError('Unknown or empty leg path')
    a=[];b=[]
    for leg in legs:
        row=[float(leg in path) for path in paths];a.append(row);b.append(float(capacity_by_leg[leg]))
        if weight_by_leg is not None:
            if 'TON_PER_TEU' not in d:raise ValueError('TON_PER_TEU required for weight limits')
            if (d.TON_PER_TEU<0).any():raise ValueError('Negative TON_PER_TEU')
            a.append([row[i]*float(d.TON_PER_TEU.iloc[i]) for i in range(len(d))]);b.append(float(weight_by_leg[leg]))
    res=linprog(-d.MC_PER_TEU.to_numpy(float),A_ub=np.asarray(a),b_ub=np.asarray(b),bounds=[(0,float(v)) for v in d.DEMAND_TEU],method='highs')
    if not res.success:raise ValueError(res.message)
    d['ALLOCATED_TEU']=np.maximum(0,res.x);d['TOTAL_MC']=d.ALLOCATED_TEU*d.MC_PER_TEU
    return d
