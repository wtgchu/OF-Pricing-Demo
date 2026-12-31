"""Portfolio-level cross-table validation for user-supplied pricing data."""

def pricing_coverage(routes, thc, eqi):
    thc_keys=set(zip(thc.REGION.astype(str).str.upper(),thc.CNTR.astype(str).str.upper()))
    eqi_keys=set(zip(eqi.PORT.astype(str).str.upper(),eqi.CNTR.astype(str).str.upper()))
    needed_thc=set(zip(routes.POL.astype(str).str[:2].str.upper(),routes.CNTR.astype(str).str.upper())) | set(zip(routes.POD.astype(str).str[:2].str.upper(),routes.CNTR.astype(str).str.upper()))
    needed_eqi=set(zip(routes.POL.astype(str).str.upper(),routes.CNTR.astype(str).str.upper())) | set(zip(routes.POD.astype(str).str.upper(),routes.CNTR.astype(str).str.upper()))
    return {'missing_thc':sorted(needed_thc-thc_keys),'missing_eqi':sorted(needed_eqi-eqi_keys)}
