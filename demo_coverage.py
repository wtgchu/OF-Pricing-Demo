"""Fully synthetic intra-Asia routes, all linked by the same master keys."""
FEATURED_TRADES={'SGSIN to VNHPH - 20DC': {'POL': 'SGSIN', 'POD': 'VNHPH', 'CNTR': '20DC', 'SVC': 'AX1'}, 'SGSIN to MYPKG - 20DC': {'POL': 'SGSIN', 'POD': 'MYPKG', 'CNTR': '20DC', 'SVC': 'AX1'}, 'SGSIN to CNSHK - 20DC': {'POL': 'SGSIN', 'POD': 'CNSHK', 'CNTR': '20DC', 'SVC': 'AX1'}, 'SGSIN to TWKHH - 20DC': {'POL': 'SGSIN', 'POD': 'TWKHH', 'CNTR': '20DC', 'SVC': 'AX1'}}

def coverage_status(trade,service_costs,shipments,capacity,markets,min_voyages=5):
    p,d,e,s=(trade[k] for k in ('POL','POD','CNTR','SVC'))
    route=service_costs[(service_costs.POL==p)&(service_costs.POD==d)&(service_costs.CNTR==e)&(service_costs.SVC==s)]
    history=shipments[(shipments.POL==p)&(shipments.POD==d)&(shipments.CNTR==e)]
    voyages=capacity[(capacity.SVC==s)&(capacity.POD==d)]
    return {'cost':not route.empty,'historical':history.VOYAGE.nunique()>=min_voyages,'capacity':not voyages.empty,'quote_market':p[:2]+'-'+d[:2] in markets}
