"""Capacity-pressure advisory, not an estimated market-clearing price.

Only use time-safe completed-voyage forecasts. P10/P90 are heuristic ranges,
not calibrated probabilities. No automatic freight multiplier is applied.
"""
import math

def advise(forecast, capacity, backtest=None, min_evaluations=20, max_wape=.30):
    if not forecast or not math.isfinite(float(capacity)) or float(capacity)<=0:
        return {'status':'unavailable','reason':'No eligible forecast or effective capacity.'}
    if not backtest or int(backtest.get('n',0))<min_evaluations:
        return {'status':'unvalidated','reason':'Not enough chronological forecast evaluations.'}
    seasonal=backtest.get('seasonal',{})
    baseline=backtest.get('baseline',{})
    sw=float(seasonal.get('wape',float('nan')))
    bw=float(baseline.get('wape',float('nan')))
    if not (math.isfinite(sw) and math.isfinite(bw)) or min(sw,bw)>max_wape:
        return {'status':'unvalidated','reason':'Forecast WAPE exceeds the demonstration quality gate.'}
    # Select the model that actually performed better out of sample.
    method='Seasonal pickup' if sw<bw else 'Nonseasonal pickup'
    if method=='Seasonal pickup':
        final=float(forecast['forecast'])
        lower=float(forecast['p10']); upper=float(forecast['p90'])
    else:
        final=float(forecast['baseline'])
        # Seasonal residual intervals are not valid for a different center; show no bands.
        lower=upper=None
    pressure=final/float(capacity)
    # Descriptive comparison to capacity, not a universal fare-adjustment rule.
    if lower is not None and lower>=capacity:
        label='Review higher contribution threshold'
        reason='Even the lower illustrative pickup scenario reaches available capacity.'
    elif upper is not None and upper<capacity:
        label='Consider cargo development'
        reason='The upper illustrative pickup scenario remains below capacity.'
    elif pressure>=1:
        label='Review capacity and booking mix'
        reason='Point forecast meets or exceeds available capacity; uncertainty remains.'
    else:
        label='Monitor capacity pressure'
        reason='Capacity pressure is not conclusive at this forecast horizon.'
    return {'status':'ok','label':label,'reason':reason,'method':method,
            'forecast':final,'utilization':pressure,'p10':lower,'p90':upper,
            'wape':min(sw,bw),'n':int(backtest['n'])}
