"""Safe display and applicability checks for synthetic quote-response experiments."""
import math

def choice_evidence(fit,market,coverage):
    model=fit.get('model') or {}
    baseline=fit.get('baseline') or {}
    m=model.get('Brier'); b=baseline.get('Brier')
    if m is None or b is None or not all(math.isfinite(float(v)) for v in (m,b)):
        return {'eligible':False,'reason':'Model diagnostics unavailable; recommendation withheld.','summary':''}
    if market not in coverage:
        return {'eligible':False,'reason':f'{market} has no matching quote-response training market. Recommendation withheld.','summary':''}
    if fit.get('price_coefficient',0)>=0 or float(m)>=float(b):
        return {'eligible':False,'reason':'Holdout model did not pass directional and baseline checks. Recommendation withheld.','summary':''}
    ece=fit.get('ece')
    if ece is None or not math.isfinite(float(ece)):
        return {'eligible':False,'reason':'Calibration diagnostic unavailable; recommendation withheld.','summary':''}
    return {'eligible':True,'reason':'','summary':f"Synthetic holdout: Brier {float(m):.3f} vs baseline {float(b):.3f}; calibration gap {float(ece):.1%}; {int(fit.get('n_holdout',0)):,} observations."}

def comparison_metrics(fit):
    m=fit.get('model') or {};b=fit.get('baseline') or {}
    return f"Holdout Brier: {m.get('Brier','N/A')} vs baseline {b.get('Brier','N/A')}; log loss: {m.get('LogLoss','N/A')}; calibration gap: {fit.get('ece','N/A')}. This is predictive validation on synthetic data, not causal or policy uplift validation."
