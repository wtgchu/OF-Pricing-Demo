"""Transparent public pricing engine. All costs are terminal-only; no BK/ADJ allocation."""
import math
import pandas as pd

TERMS=('CY/CY','FI/CY','CY/FO','FI/FO')
STRUCTURES=('Subject to both end THC','Include origin THC','Include destination THC','Include both end THC')

def validate_pricing_tables(service_costs, thc, eqi):
    for frame,cols,name in [(service_costs,['SVC','POL','POD','CNTR','ROUTING','ORIGIN_COST','TS_COST','DEST_COST','VC'],'service_costs'),(thc,['REGION','CNTR','OTHC','DTHC'],'thc_tariff'),(eqi,['PORT','CNTR','EXPORT_EQI','IMPORT_EQI'],'eqi_master')]:
        missing=set(cols)-set(frame.columns)
        if missing:raise ValueError(f'{name}: missing {sorted(missing)}')
        if frame[cols].isna().any().any():raise ValueError(f'{name}: missing values')
    if (service_costs.POL.str[:2]==service_costs.POD.str[:2]).any():raise ValueError('Same-country port pairs are not supported')
    if service_costs.duplicated(['SVC','POL','POD','CNTR','ROUTING']).any():raise ValueError('Duplicate service cost key')
    if thc.duplicated(['REGION','CNTR']).any() or eqi.duplicated(['PORT','CNTR']).any():raise ValueError('Duplicate tariff key')
    for col in ['ORIGIN_COST','TS_COST','DEST_COST','VC']:
        service_costs[col]=pd.to_numeric(service_costs[col],errors='raise')
        if not service_costs[col].map(math.isfinite).all() or (service_costs[col]<0).any():raise ValueError(f'Invalid {col}')
    if ((service_costs.ORIGIN_COST+service_costs.TS_COST+service_costs.DEST_COST-service_costs.VC).abs()>.011).any():raise ValueError('VC must equal origin + transshipment + destination costs')
    for col in ['OTHC','DTHC']:
        thc[col]=pd.to_numeric(thc[col],errors='raise')
        if (thc[col]<0).any() or not thc[col].map(math.isfinite).all():raise ValueError('Invalid THC')
    for col in ['EXPORT_EQI','IMPORT_EQI']:
        eqi[col]=pd.to_numeric(eqi[col],errors='raise')
        if not eqi[col].map(math.isfinite).all():raise ValueError('Invalid EQI')
    if ((eqi.EXPORT_EQI+eqi.IMPORT_EQI).abs()>.011).any():raise ValueError('Port import EQI must be negative of export EQI')
    return True

def quote(route,thc,eqi,of,structure='Subject to both end THC',term='CY/CY',soc=False,containers=1,bl_count=1,custom=None):
    if term not in TERMS or structure not in STRUCTURES:raise ValueError('Invalid term or rate structure')
    if route.POL[:2]==route.POD[:2]:raise ValueError('Same-country port pair not supported')
    if not math.isfinite(float(of)) or of<1 or containers<1 or bl_count<1:raise ValueError('OF must be >= USD 1; quantity must be positive')
    fi=term.startswith('FI/');fo=term.endswith('/FO')
    origin_charge=0 if fi or structure in ('Include origin THC','Include both end THC') else float(thc['OTHC'])
    dest_charge=0 if fo or structure in ('Include destination THC','Include both end THC') else float(thc['DTHC'])
    adjusted_vc=float(route.VC)-(float(route.ORIGIN_COST) if fi else 0)-(float(route.DEST_COST) if fo else 0)
    eqi_value=0 if soc else float(eqi)
    extra_rev=0.; lines=[]
    for item in (custom or []):
        if not str(item.get('Charge','')).strip():continue
        amount=float(item['Amount']);basis=item['Basis'];included=item['Treatment']=='Included'
        if not math.isfinite(amount) or amount<0 or basis not in ('Per CNTR','Per BL') or item['Treatment'] not in ('Included','Subject To'):raise ValueError('Invalid surcharge')
        quantity=containers if basis=='Per CNTR' else bl_count
        value=amount*quantity
        if not included:extra_rev+=value
        lines.append({'Charge':str(item['Charge']),'Basis':basis,'Treatment':item['Treatment'],'Amount':amount,'Total':value})
    thc_rev=origin_charge+dest_charge
    revenue=of*containers+thc_rev*containers+extra_rev
    mc0=revenue-adjusted_vc*containers
    mc3=mc0-eqi_value*containers
    return {'vc':adjusted_vc,'eqi':eqi_value,'othc':origin_charge,'dthc':dest_charge,'thc_revenue':thc_rev,
            'mc0':mc0,'mc3':mc3,'mc0_per_cntr':mc0/containers,'mc3_per_cntr':mc3/containers,
            'revenue':revenue,'break_even_of':adjusted_vc+eqi_value-thc_rev-extra_rev/containers,
            'lowest_of':1.,'custom_lines':lines}

def lookup_tariff(route,thc_table,eqi_table):
    t=thc_table.set_index(['REGION','CNTR']);e=eqi_table.set_index(['PORT','CNTR'])
    try:
        origin=t.loc[(route.POL[:2],route.CNTR)];dest=t.loc[(route.POD[:2],route.CNTR)]
        eqi=float(e.loc[(route.POL,route.CNTR),'EXPORT_EQI'])+float(e.loc[(route.POD,route.CNTR),'IMPORT_EQI'])
    except KeyError as ex:raise ValueError(f'Tariff not available: {ex}') from ex
    return {'OTHC':float(origin.OTHC),'DTHC':float(dest.DTHC)},eqi
