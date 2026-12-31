"""Joint OD price-volume and competing-POD allocation, synthetic decision experiment.

Research-inspired stochastic capacity allocation, NOT an identified causal price response.
Existing bookings are never repriced. Capacity/weight proxies are disclosed.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import expit


def _path(ports, origin, destination):
    if origin not in ports or destination not in ports: raise ValueError('OD absent from rotation')
    a,b=ports.index(origin),ports.index(destination)
    if b<=a: raise ValueError('Destination must be downstream of origin')
    return list(range(a,b))


def optimize_voyage_prices(fit, reference_of, current_of, break_even_of, future_inquiries,
                           rotation, pol, pod, competing, remaining_capacity_by_leg,
                           teu_per_container=1., days_to_etd=14, utilization=.75,
                           spot=True, transit_days=12, draws=80, seed=731, holdout_draws=120):
    ports=[p.strip() for p in rotation.split('>')]
    if len(ports)!=len(set(ports)) or len(ports)<2: raise ValueError('Invalid rotation')
    target=_path(ports,pol,pod)
    legs=len(ports)-1
    capacities=np.asarray(remaining_capacity_by_leg,dtype=float)
    if capacities.shape!=(legs,) or not np.all(np.isfinite(capacities)) or np.any(capacities<0):
        raise ValueError('A remaining capacity is required for each leg')
    if min(reference_of,current_of,teu_per_container)<=0 or future_inquiries<0: raise ValueError('Invalid quote or demand inputs')
    if not 0<=utilization<=1.2 or not 1<=days_to_etd<=28 or not 1<=transit_days<=28: raise ValueError('Out of training feature range')
    rows=[]
    for r in competing.to_dict('records'):
        if float(r['DEMAND_TEU'])<0: raise ValueError('Negative competing demand')
        if r['POD']==pod: continue  # target demand comes only from the price-response model
        try: path=_path(ports,pol,str(r['POD']))
        except ValueError: continue
        rows.append((path,float(r['DEMAND_TEU']),float(r['MC_PER_TEU'])))
    paths=[target]+[r[0] for r in rows]
    A=np.zeros((legs,len(paths)))
    for j,path in enumerate(paths): A[path,j]=1
    prices=np.unique(np.r_[np.linspace(.7*reference_of,1.3*reference_of,41),current_of])
    beta=np.asarray(fit['beta'])
    x=np.column_stack([np.ones(len(prices)),prices/reference_of-1,
       np.full(len(prices),days_to_etd/28),np.full(len(prices),utilization),
       np.full(len(prices),float(spot)),np.full(len(prices),transit_days/25)])
    probs=expit(x@beta)
    rng=np.random.default_rng(seed)
    # Paired random uniforms and shared competitor shocks for all candidate prices.
    uniforms=rng.random((draws,int(np.ceil(future_inquiries))))
    comp_shocks=rng.lognormal(-.5*.18**2,.18,size=(draws,len(rows)))
    def evaluate(p, prob, uniforms, comp_shocks):
        total=[]; accepted=[]; target_mcs=[]
        for k in range(len(uniforms)):
            target_cntr=int(np.sum(uniforms[k]<prob))
            demand=np.array([target_cntr*teu_per_container]+[r[1]*comp_shocks[k,j] for j,r in enumerate(rows)])
            margin=np.array([(p-break_even_of)/teu_per_container]+[r[2] for r in rows])
            solution=linprog(-margin,A_ub=A,b_ub=capacities,bounds=[(0,float(d)) for d in demand],method="highs")
            if not solution.success: raise ValueError("Capacity LP failed")
            total.append(-solution.fun); accepted.append(solution.x[0]/teu_per_container)
            target_mcs.append(solution.x[0]*margin[0])
        return np.array(total),np.array(accepted),np.array(target_mcs)
    results=[]
    for p,prob in zip(prices,probs):
        total,accepted,target_mcs=evaluate(p,prob,uniforms,comp_shocks)
        results.append({'OF':float(p),'Conversion probability':float(prob),
            'Expected new CNTR':float(np.mean(accepted)),
            'Expected voyage future MC3':float(np.mean(total)),
            'Expected target MC3':float(np.mean(target_mcs)),
            'P10 future MC3':float(np.quantile(total,.1))})
    curve=pd.DataFrame(results)
    best=curve.iloc[int(curve['Expected voyage future MC3'].argmax())]
    current=curve.iloc[int(np.argmin(abs(curve.OF-current_of)))]
    # Select on training scenarios; independently evaluate the two frozen prices.
    if holdout_draws < 20: raise ValueError('Holdout requires at least 20 scenarios')
    hrng=np.random.default_rng(seed+100003)
    hu=hrng.random((holdout_draws,int(np.ceil(future_inquiries))))
    hc=hrng.lognormal(-.5*.18**2,.18,size=(holdout_draws,len(rows)))
    bp=float(best['OF']); cp=float(current['OF'])
    bprob=float(expit(np.array([1.,bp/reference_of-1,days_to_etd/28,utilization,float(spot),transit_days/25])@beta))
    cprob=float(expit(np.array([1.,cp/reference_of-1,days_to_etd/28,utilization,float(spot),transit_days/25])@beta))
    bv,_,_=evaluate(bp,bprob,hu,hc)
    cv,_,_=evaluate(cp,cprob,hu,hc)
    paired=bv-cv
    se=float(np.std(paired,ddof=1)/np.sqrt(len(paired)))
    holdout={'recommended_of':bp,'current_of':cp,'mean_delta':float(np.mean(paired)),
             'ci95_low':float(np.mean(paired)-1.96*se),
             'ci95_high':float(np.mean(paired)+1.96*se),
             'draws':int(holdout_draws),
             'supported_uplift':bool(np.mean(paired)-1.96*se>0)}
    return {'curve':curve,'best':best.to_dict(),'current':current.to_dict(),
        'holdout':holdout,
        'delta':float(best['Expected voyage future MC3']-current['Expected voyage future MC3']),
        'legs':len(target),'competing_pods':len(rows),'draws':draws,
        'capacity_binding':bool(np.any(capacities<=0)),
        'limitations':'Synthetic one-shot price response; inferred inquiries; forecast demand is net pickup; equal assumed per-leg capacity; no BWA, existing booking leg detail or negotiation history. LP allows divisible cargo and is a perfect-information allocation upper bound.'}
