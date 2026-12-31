"""Research demonstration: price-response-to-volume scenario, not causal market elasticity.

The response curve is trained on synthetic quote outcomes. Multiplying baseline
potential inquiries by acceptance probabilities yields expected *incremental*
booked containers. Existing bookings are excluded. Policy evaluation on held-out
synthetic inquiries tests the pricing objective in the same stylized environment.
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from quote_choice import features, _fit

REQUIRED = {'DATE','MARKET','OF','MARKET_REFERENCE_OF','DAYS_TO_ETD','UTILIZATION','SPOT','TRANSIT_DAYS','ACCEPTED'}


def train_market(quotes, market, min_train=100, min_test=30):
    missing = REQUIRED-set(quotes.columns)
    if missing: raise ValueError(f'Missing fields: {sorted(missing)}')
    d=quotes.loc[quotes.MARKET.eq(market)].copy()
    d['DATE']=pd.to_datetime(d.DATE)
    d=d.sort_values('DATE')
    if len(d)<min_train+min_test or d.ACCEPTED.nunique()!=2:
        raise ValueError('Insufficient market-specific quote history')
    cut=int(len(d)*.75)
    if cut<min_train or len(d)-cut<min_test: raise ValueError('Insufficient train/holdout rows')
    train,test=d.iloc[:cut],d.iloc[cut:]
    if train.ACCEPTED.nunique()!=2: raise ValueError('Training outcomes lack variation')
    beta=_fit(train)
    p=expit(features(test)@beta)
    base=np.full(len(test),train.ACCEPTED.mean())
    brier=float(np.mean((p-test.ACCEPTED.to_numpy())**2))
    baseline=float(np.mean((base-test.ACCEPTED.to_numpy())**2))
    return {'beta':beta,'train_n':len(train),'test_n':len(test),'brier':brier,
            'baseline_brier':baseline,'price_coefficient':float(beta[1]),
            'train_end':str(train.DATE.max().date()),'test_start':str(test.DATE.min().date())}


def scenario_curve(fit, reference_of, current_of, break_even_of, baseline_inquiries,
                   available_teu, teu_per_cntr=1., days_to_etd=14, utilization=.75,
                   spot=True, transit_days=12, opportunity_cost_per_cntr=0.,
                   grid_size=121):
    """Fixed inquiry pool; quote response changes expected conversion, not inquiry count.

    Objective is expected *incremental* MC3, excluding committed bookings.
    Expected volume is capped by available TEU. This cap is a deterministic
    approximation, not an exact expectation of stochastic min(demand, capacity).
    """
    if min(reference_of,current_of,baseline_inquiries,available_teu,teu_per_cntr)<=0:
        raise ValueError('Price, demand, capacity and TEU conversion must be positive')
    if not 0<=utilization<=1.2 or not 1<=days_to_etd<=28 or not 1<=transit_days<=28:
        raise ValueError('Scenario outside supported feature ranges')
    prices=np.unique(np.append(np.linspace(.65*reference_of,1.45*reference_of,grid_size),current_of))
    x=np.column_stack([np.ones(len(prices)),prices/reference_of-1,
        np.full(len(prices),days_to_etd/28),np.full(len(prices),utilization),
        np.full(len(prices),int(spot)),np.full(len(prices),transit_days/25)])
    probabilities=expit(x@fit['beta'])
    demand=baseline_inquiries*probabilities
    accepted=np.minimum(demand,available_teu/teu_per_cntr)
    margin=prices-break_even_of-opportunity_cost_per_cntr
    expected=accepted*margin
    df=pd.DataFrame({'OF':prices,'Conversion probability':probabilities,
        'Expected incremental CNTR':accepted,'Expected incremental TEU':accepted*teu_per_cntr,
        'MC3 per CNTR':prices-break_even_of,
        'Expected net MC3':expected})
    best=df.iloc[int(np.argmax(expected))]
    current=df.iloc[int(np.argmin(abs(df.OF-current_of)))]
    return {'curve':df,'best':best.to_dict(),'current':current.to_dict(),
            'delta':float(best['Expected net MC3']-current['Expected net MC3']),
            'boundary':int(np.argmax(expected)) in (0,len(df)-1),
            'demand_is_synthetic':True}


def evaluate_heldout(fit, quotes, market, break_even_of, reference_of):
    """Diagnostic only: realized net contribution per inquiry for fixed prices.

    Not an unbiased policy evaluation: historical quotes were not randomized.
    We report probability calibration instead of claiming realized uplift.
    """
    d=quotes.loc[quotes.MARKET.eq(market)].copy().sort_values('DATE')
    cut=int(len(d)*.75)
    test=d.iloc[cut:]
    pred=expit(features(test)@fit['beta'])
    return {'holdout_n':len(test),'holdout_brier':float(np.mean((pred-test.ACCEPTED.to_numpy())**2)),
            'baseline_brier':fit['baseline_brier']}
