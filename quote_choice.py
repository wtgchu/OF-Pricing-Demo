"""Synthetic quote acceptance experiment; never substitute for observed market response.
Train/holdout separated chronologically. Logistic demand is estimated rather than hard-coded
into the optimizer. This module is an illustrative choice-based pricing experiment.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

FEATURES=['relative_price','days_to_etd_scaled','utilization','spot','transit_scaled']
SUPPORTED_SYNTHETIC_MARKETS=set(pd.read_csv(__import__('pathlib').Path(__file__).parent/'data'/'quotes.csv',usecols=['MARKET']).MARKET)

def generate_quotes(seed=1604,n=9000):
    """Return reproducible, market-stratified samples of the bundled synthetic quotes."""
    data=pd.read_csv(__import__('pathlib').Path(__file__).parent/'data'/'quotes.csv')
    markets=sorted(data.MARKET.unique())
    if n < len(markets):raise ValueError('n must cover each synthetic market')
    rng=np.random.default_rng(seed)
    count,rem=divmod(n,len(markets))
    parts=[]
    for i,m in enumerate(markets):
        sub=data[data.MARKET.eq(m)]
        idx=rng.choice(len(sub),size=count+(i<rem),replace=(count+(i<rem)>len(sub)))
        parts.append(sub.iloc[idx])
    return pd.concat(parts,ignore_index=True).sort_values('DATE').reset_index(drop=True)

def features(df):
    return np.column_stack([np.ones(len(df)),df.OF.to_numpy()/df.MARKET_REFERENCE_OF.to_numpy()-1,
        df.DAYS_TO_ETD.to_numpy()/28,df.UTILIZATION.to_numpy(),df.SPOT.to_numpy(),df.TRANSIT_DAYS.to_numpy()/25])

def _fit(train):
    x=features(train); y=train.ACCEPTED.to_numpy(dtype=float)
    def loss(b):
        z=x@b
        return np.logaddexp(0,z).sum()-np.dot(y,z)+.002*np.dot(b[1:],b[1:])
    res=minimize(loss,np.zeros(x.shape[1]),method='BFGS',options={'maxiter':250})
    return res.x

def _metrics(y,p):
    return {'Brier':float(np.mean((p-y)**2)), 'LogLoss':float(-np.mean(y*np.log(np.clip(p,1e-8,1))+(1-y)*np.log(np.clip(1-p,1e-8,1))))}

def train_and_validate(df):
    required={'DATE','MARKET','OF','MARKET_REFERENCE_OF','DAYS_TO_ETD','UTILIZATION','SPOT','TRANSIT_DAYS','ACCEPTED'}
    missing=required-set(df.columns)
    if missing:raise ValueError(f'Missing quote fields: {sorted(missing)}')
    d=df.copy();d['DATE']=pd.to_datetime(d.DATE)
    d=d.sort_values('DATE').reset_index(drop=True)
    if len(d)<300 or d.ACCEPTED.nunique()<2:raise ValueError('At least 300 quotes with both outcomes required')
    cut=int(len(d)*.75);train=d.iloc[:cut];test=d.iloc[cut:]
    beta=_fit(train)
    pred=expit(features(test)@beta)
    base=np.full(len(test),train.ACCEPTED.mean())
    bins=np.linspace(0,1,11)
    groups=np.minimum(np.searchsorted(bins,pred,side='right')-1,9)
    calibration=[]
    for k in range(10):
        mask=groups==k
        if mask.any():calibration.append({'Probability band':f'{k*10}–{(k+1)*10}%', 'Count':int(mask.sum()), 'Predicted':float(pred[mask].mean()), 'Observed':float(test.ACCEPTED.to_numpy()[mask].mean())})
    ece=sum(row['Count']*abs(row['Predicted']-row['Observed']) for row in calibration)/len(test)
    return {'calibration_bins':pd.DataFrame(calibration),'ece':float(ece),'market_coverage':sorted(set(train.MARKET)), 'beta':beta,'n_train':len(train),'n_holdout':len(test),
      'model':_metrics(test.ACCEPTED.to_numpy(),pred),'baseline':_metrics(test.ACCEPTED.to_numpy(),base),
      'price_coefficient':float(beta[1]),'calibration':pd.DataFrame({'actual':test.ACCEPTED.to_numpy(),'predicted':pred})}

def recommend_of(fit,reference_of,break_even_of,days_to_etd=14,utilization=.75,spot=False,transit_days=12,space_cost=0,quantity=1):
    """Optimize estimated expected incremental contribution per container.
    space_cost is for the entire quoted shipment; not market willingness-to-pay.
    """
    if reference_of<=0 or quantity<=0:raise ValueError('Invalid reference or quantity')
    if not (0 <= utilization <= 1.2 and 1 <= days_to_etd <= 28 and 1 <= transit_days <= 28):
        raise ValueError('Scenario outside model covariate ranges')
    lo=max(1.,.6*reference_of);hi=1.6*reference_of
    prices=np.linspace(lo,hi,151)
    b=fit['beta']
    x=np.column_stack([np.ones(len(prices)),prices/reference_of-1,
       np.full(len(prices),days_to_etd/28),np.full(len(prices),utilization),
       np.full(len(prices),float(spot)),np.full(len(prices),transit_days/25)])
    prob=expit(x@b)
    margin=prices-break_even_of-space_cost/quantity
    ev=prob*margin
    i=int(np.argmax(ev))
    current_price=float(np.clip(break_even_of+100.,lo,hi))
    return {'recommended_of':float(prices[i]),'acceptance_probability':float(prob[i]),
        'expected_net_value_per_cntr':float(ev[i]),'range_min':float(lo),'range_max':float(hi),
        'curve':pd.DataFrame({'OF':prices,'Acceptance probability':prob,'Expected net contribution':ev}),
        'at_boundary':i in (0,len(prices)-1), 'reference_of':float(reference_of)}
