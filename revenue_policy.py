"""Transparent two-fare capacity protection and common-random Monte Carlo.

Scenario model, not estimated price elasticity. All MC inputs are USD/TEU.
Low-fare bookings arrive first and become firm; high-fare demand arrives later.
No displaced bookings, contract guarantees, or unknown capacity are modeled.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm

@dataclass(frozen=True)
class RMInputs:
    capacity: float
    low_mc: float
    high_mc: float
    low_mean: float
    low_sd: float
    high_mean: float
    high_sd: float


def check(p):
    values=np.array([p.capacity,p.low_mc,p.high_mc,p.low_mean,p.low_sd,p.high_mean,p.high_sd],float)
    if not np.isfinite(values).all() or p.capacity<=0 or p.low_mc<=0 or p.high_mc<=p.low_mc or min(p.low_mean,p.low_sd,p.high_mean,p.high_sd)<0:
        raise ValueError('Capacity must be positive, high MC > low MC > 0, and demand inputs nonnegative and finite.')


def littlewood_protection(p):
    """Littlewood quantile, appropriate under plentiful earlier low-fare demand."""
    check(p)
    if p.high_sd==0: return float(np.clip(p.high_mean,0,p.capacity))
    return float(np.clip(norm.ppf(1-p.low_mc/p.high_mc,loc=p.high_mean,scale=p.high_sd),0,p.capacity))


def sample_demands(p,draws=4000,seed=2026,high_samples=None):
    check(p)
    if not 100<=draws<=20000: raise ValueError('Draws must be between 100 and 20,000.')
    rng=np.random.default_rng(seed)
    low=np.maximum(0,rng.normal(p.low_mean,p.low_sd,draws)) if p.low_sd else np.full(draws,p.low_mean)
    if high_samples is not None:
        s=np.asarray(high_samples,dtype=float)
        if len(s)<6 or not np.isfinite(s).all() or (s<0).any(): raise ValueError('Historical proxy requires six valid nonnegative voyage observations.')
        high=rng.choice(s,size=draws,replace=True)
    else:
        high=np.maximum(0,rng.normal(p.high_mean,p.high_sd,draws)) if p.high_sd else np.full(draws,p.high_mean)
    return low,high


def outcomes(p,protection,low,high,firm_quote_teu=0,firm_quote_mc_per_teu=0):
    """Firm quote is reserved before low demand, then low and high bookings arrive.
    This is a conditional acceptance scenario, not a probability of accepting the quote.
    """
    check(p)
    low=np.asarray(low,dtype=float);high=np.asarray(high,dtype=float)
    if low.shape!=high.shape or not np.isfinite(low).all() or not np.isfinite(high).all() or (low<0).any() or (high<0).any():
        raise ValueError('Invalid demand samples')
    if not 0<=protection<=p.capacity or not 0<=firm_quote_teu<=p.capacity or not np.isfinite(firm_quote_mc_per_teu):
        raise ValueError('Invalid protection or firm booking')
    available=p.capacity-firm_quote_teu
    reserved=min(protection,available)
    low_accepted=np.minimum(low,max(0,available-reserved))
    high_accepted=np.minimum(high,available-low_accepted)
    total=low_accepted*p.low_mc+high_accepted*p.high_mc+firm_quote_teu*firm_quote_mc_per_teu
    return total,low_accepted,high_accepted


def evaluate(p,draws=4000,seed=2026,high_samples=None,quote_teu=0,quote_mc_per_teu=0,grid_points=101):
    """Optimize a protection policy on independent training draws; evaluate on holdout draws.
    Common holdout draws compare policies and firm quote counterfactuals fairly.
    """
    check(p)
    if quote_teu<0 or quote_teu>p.capacity: raise ValueError('Quote TEU exceeds scenario capacity')
    low_train,high_train=sample_demands(p,draws,seed,high_samples)
    low_test,high_test=sample_demands(p,draws,seed+1,high_samples)
    # Grid-based policy accounts for uncertain low-fare demand, unlike an unconditional Littlewood quantile.
    grid=np.linspace(0,p.capacity,grid_points)
    training=np.array([outcomes(p,float(y),low_train,high_train)[0].mean() for y in grid])
    chosen=float(grid[np.argmax(training)])
    littlewood=littlewood_protection(p) if high_samples is None else float(np.clip(np.quantile(np.asarray(high_samples),1-p.low_mc/p.high_mc),0,p.capacity))
    policies={'No protection':0.,'Littlewood reference':littlewood,'Simulation-selected':chosen,'Full protection':p.capacity}
    rows=[]
    for label,y in policies.items():
        total,accepted_low,accepted_high=outcomes(p,y,low_test,high_test)
        rows.append({'Policy':label,'Protected TEU':y,'Expected MC':float(total.mean()),'P10 MC':float(np.quantile(total,.1)),
                     'P90 MC':float(np.quantile(total,.9)),'Low accepted TEU':float(accepted_low.mean()),
                     'High accepted TEU':float(accepted_high.mean())})
    # Compare optimal *other-cargo* policy with and without accepting a firm incremental quote.
    # Choose each policy on training draws only; estimate opportunity cost on held-out draws.
    baseline_policy=float(grid[np.argmax(training)])
    base_opt=float(outcomes(p,baseline_policy,low_test,high_test)[0].mean())
    if quote_teu:
        remaining_grid=np.linspace(0,p.capacity-quote_teu,grid_points)
        after_training=np.array([outcomes(p,float(y),low_train,high_train,firm_quote_teu=quote_teu,firm_quote_mc_per_teu=0)[0].mean() for y in remaining_grid])
        after_policy=float(remaining_grid[np.argmax(after_training)])
        after_opt=float(outcomes(p,after_policy,low_test,high_test,firm_quote_teu=quote_teu,firm_quote_mc_per_teu=0)[0].mean())
        opportunity=float(max(0,base_opt-after_opt))
        quote_mc=float(quote_teu*quote_mc_per_teu)
    else:
        opportunity=0.;quote_mc=0.
    return {'policies':rows,'chosen_protection':chosen,'littlewood_protection':littlewood,
            'opportunity_cost':opportunity,'quote_mc':quote_mc,'net_quote_value':quote_mc-opportunity,
            'baseline_other_mc':float(base_opt),'scenario':'historical lifted-volume proxy' if high_samples is not None else 'manual demand scenario',
            'draws':draws,'seed':seed,'assumptions':'Firm low-fare bookings; high-fare demand arrives later; common holdout draws; no price elasticity or multi-leg availability.'}
