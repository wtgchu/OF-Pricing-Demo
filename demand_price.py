"""Synthetic demand-price function (DPF) with independent holdout evaluation.

Research-informed prototype; no real carrier elasticity is claimed. Price variation
is randomized in the *synthetic experiment*, not observed from a carrier.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, linprog
from scipy.special import gammaln


def generate_panel(reference_of, market='ASIA', seed=2026, weeks=156):
    """Generate a transparent synthetic experiment, with independent price assignment.

    Independent prices are essential: otherwise the model confounds seasonal demand
    with the carrier's pricing response to demand. Segment/season parameters are
    synthetic design choices, not externally measured elasticities.
    """
    if reference_of <= 0 or weeks < 70:
        raise ValueError('Positive reference OF and >=70 weeks required')
    rng=np.random.default_rng(seed)
    t=np.arange(weeks)
    price_ratio=np.exp(rng.uniform(np.log(.70),np.log(1.35),weeks))
    holiday=((t%52>=3)&(t%52<=7)).astype(float)
    seasonal=np.sin(2*np.pi*(t%52)/52)
    trend=(t-weeks/2)/weeks
    # Heterogeneous, unobserved weekly demand shocks are shared across prices.
    elasticity=-1.15-0.15*(sum(map(ord,str(market)))%5)
    latent=np.log(13.0)+elasticity*np.log(price_ratio)+.20*seasonal-.32*holiday+.10*trend
    volume=rng.poisson(np.exp(latent)*rng.lognormal(-.5*.12**2,.12,weeks))
    return pd.DataFrame({'week':t,'OF':reference_of*price_ratio,'reference_of':reference_of,
        'season_sin':seasonal,'holiday':holiday,'trend':trend,'volume':volume})


def _features(df):
    return np.column_stack([np.ones(len(df)),np.log(df.OF.to_numpy()/df.reference_of.to_numpy()),
        df.season_sin.to_numpy(),df.holiday.to_numpy(),df.trend.to_numpy()])


def fit_dpf(panel):
    """Poisson log-link price-volume regression, chronological holdout.

    The fitted elasticity is the log-price coefficient, not an arbitrary multiplier.
    """
    panel=panel.sort_values('week').reset_index(drop=True)
    if len(panel)<70 or (panel.OF<=0).any() or (panel.reference_of<=0).any() or (panel.volume<0).any():
        raise ValueError('Invalid price-volume panel')
    cut=int(.75*len(panel)); tr=panel.iloc[:cut]; te=panel.iloc[cut:]
    x=_features(tr); y=tr.volume.to_numpy(dtype=float)
    def objective(b):
        eta=np.clip(x@b,-15,15); mu=np.exp(eta)
        return float(np.sum(mu-y*eta)+.001*np.dot(b[1:],b[1:]))
    result=minimize(objective,np.array([np.log(max(1,y.mean())),-1.,0.,0.,0.]),method='BFGS')
    if not np.all(np.isfinite(result.x)):raise ValueError('DPF fitting failed')
    beta=result.x
    pred=np.exp(np.clip(_features(te)@beta,-15,15))
    baseline=np.full(len(te),tr.volume.mean())
    mae=float(np.mean(abs(pred-te.volume.to_numpy())))
    base_mae=float(np.mean(abs(baseline-te.volume.to_numpy())))
    return {'beta':beta,'elasticity':float(beta[1]),'mae':mae,'baseline_mae':base_mae,
            'train_n':len(tr),'test_n':len(te),'holdout_start_week':int(te.week.min()),
            'fit_ok':bool(beta[1]<0 and mae<base_mae)}


def _path(ports, origin, destination):
    if origin not in ports or destination not in ports:raise ValueError('OD absent from rotation')
    a,b=ports.index(origin),ports.index(destination)
    if b<=a:raise ValueError('Destination must be downstream of origin')
    return list(range(a,b))


def optimize_dpf_voyage(fit, reference_of, current_of, break_even_of, baseline_pickup_cntr,
                        rotation, pol, pod, competing, remaining_teu_by_leg,
                        teu_per_cntr=1., draws=40, holdout_draws=80, seed=731,
                        ton_per_cntr=12., remaining_tons_by_leg=None, season_sin=0.,holiday=0.):
    """Joint future-cargo LP benchmark with paired Monte Carlo demand scenarios.

    Existing booked cargo is *not* repriced. Remaining leg capacity is an input,
    not inferred from a single vessel-wide booking number by this function.
    The LP is a perfect-information divisible upper bound, not an online policy.
    """
    ports=[p.strip() for p in rotation.split('>')]
    if len(ports)<2 or len(set(ports))!=len(ports):raise ValueError('Invalid rotation')
    target=_path(ports,pol,pod); L=len(ports)-1
    cap=np.asarray(remaining_teu_by_leg,dtype=float)
    if cap.shape!=(L,) or not np.isfinite(cap).all() or (cap<0).any():raise ValueError('Invalid leg TEU capacities')
    if min(reference_of,current_of,teu_per_cntr,ton_per_cntr)<=0 or baseline_pickup_cntr<0:raise ValueError('Invalid price or demand')
    if remaining_tons_by_leg is not None:
        weight=np.asarray(remaining_tons_by_leg,dtype=float)
        if weight.shape!=(L,) or (weight<0).any() or not np.isfinite(weight).all():raise ValueError('Invalid leg BWA')
    else:weight=None
    rows=[]
    for r in competing.to_dict('records'):
        if str(r['POD'])==pod:continue
        try:path=_path(ports,pol,str(r['POD']))
        except ValueError:continue
        demand=float(r['DEMAND_TEU']); margin=float(r['MC_PER_TEU'])
        if not np.isfinite([demand,margin]).all() or demand<0:raise ValueError('Invalid competing demand')
        rows.append((path,demand,margin))
    A=np.zeros((L,1+len(rows)))
    for j,path in enumerate([target]+[r[0] for r in rows]):A[path,j]=1
    if weight is not None:
        tons_per_teu=np.array([ton_per_cntr/teu_per_cntr]+[12.]*len(rows))
        aub=np.vstack([A,A*tons_per_teu]); bub=np.r_[cap,weight]
    else:aub=A; bub=cap
    prices=np.unique(np.r_[np.linspace(.7*reference_of,1.3*reference_of,31),current_of])
    # Anchor the fitted DPF to forecast remaining net pickup at the reference OF.
    # This is an explicit scenario assumption, not unconstrained market demand.
    elasticity=float(fit['elasticity'])
    def mean_volume(p):return float(baseline_pickup_cntr*(p/reference_of)**elasticity)
    def draws_for(n,s):
        rng=np.random.default_rng(s)
        # Shared latent market shocks and shared uniforms across all candidate OFs.
        demand_shock=rng.lognormal(-.5*.18**2,.18,n)
        competitors=rng.lognormal(-.5*.16**2,.16,(n,len(rows)))
        uniforms=rng.random(n)
        return demand_shock,competitors,uniforms
    def eval_price(p,scenarios):
        shocks,cs,u=scenarios; totals=[]; target_volume=[]; bindings=[]
        for k in range(len(shocks)):
            # Poisson inverse-CDF sampling via a shared uniform for paired price comparison.
            from scipy.stats import poisson
            count=float(poisson.ppf(min(u[k],1-1e-12),max(0.,mean_volume(p)*shocks[k])))
            demands=np.array([count*teu_per_cntr]+[r[1]*cs[k,j] for j,r in enumerate(rows)])
            margin=np.array([(p-break_even_of)/teu_per_cntr]+[r[2] for r in rows])
            res=linprog(-margin,A_ub=aub,b_ub=bub,bounds=[(0,float(d)) for d in demands],method='highs')
            if not res.success:raise RuntimeError('Capacity allocation failed')
            totals.append(-res.fun);target_volume.append(res.x[0]/teu_per_cntr)
            bindings.append(bool(np.any(np.isclose(A@res.x,cap,atol=1e-5))))
        return np.asarray(totals),np.asarray(target_volume),np.asarray(bindings)
    train=draws_for(draws,seed); out=[]
    for p in prices:
        v,c,b=eval_price(float(p),train)
        out.append({'OF':float(p),'Expected new CNTR':float(c.mean()),
            'Expected voyage future MC3':float(v.mean()),'P10 future MC3':float(np.quantile(v,.1)),
            'Capacity binding rate':float(b.mean())})
    curve=pd.DataFrame(out);best=curve.iloc[int(curve['Expected voyage future MC3'].argmax())]
    current=curve.iloc[int(np.argmin(abs(curve.OF-current_of)))]
    hold=draws_for(holdout_draws,seed+100007)
    bv,bc,_=eval_price(float(best.OF),hold);cv,cc,_=eval_price(float(current.OF),hold)
    diff=bv-cv; delta=float(diff.mean());se=float(diff.std(ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else 0.
    return {'curve':curve,'best':best.to_dict(),'current':current.to_dict(),
        'delta':float(best['Expected voyage future MC3']-current['Expected voyage future MC3']),
        'holdout':{'recommended_of':float(best.OF),'current_of':float(current.OF),
                   'mean_delta':delta,'ci95_low':delta-1.96*se,'ci95_high':delta+1.96*se,
                   'draws':int(holdout_draws),'supported_uplift':bool(delta-1.96*se>0),
                   'incremental_cntr':float(bc.mean()-cc.mean())},
        'elasticity':elasticity,'legs':len(target),'competing_pods':len(rows),
        'limitations':'Synthetic randomized-price demand panel; elasticity is not a real carrier estimate. Historical net pickup anchors baseline demand at reference OF. Existing bookings excluded. Competing PODs use scenario demand. LP assumes divisible cargo and perfect future knowledge; BWA only if supplied. Confidence interval is Monte Carlo sampling uncertainty, not model/market uncertainty.'}
