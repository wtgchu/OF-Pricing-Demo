"""Deterministic, fully synthetic intra-Asia data. No carrier or customer records."""
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).parent/'data'; ROOT.mkdir(exist_ok=True)
SEED=20261230
PORTS={'CN':['CNSHA','CNNGB','CNSHK','CNXMN','CNQDG'],'TW':['TWKHH','TWKEL'],'HK':['HKHKG'],'SG':['SGSIN'],'MY':['MYPKG','MYTPP','MYPGU','MYKCH'],'VN':['VNHPH','VNSGN','VNDAD'],'TH':['THLCH','THBKK'],'ID':['IDJKT','IDSUB'],'PH':['PHMNL','PHCEB'],'JP':['JPTYO','JPYOK','JPOSA'],'KR':['KRPUS','KRINC']}
# Fictional service IDs; routing identifiers are synthetic and not published rotations.
SERVICES={
 'AX1':['SGSIN','MYPKG','VNHPH','CNSHK','TWKHH','KRPUS'],
 'AX2':['MYTPP','SGSIN','VNSGN','THLCH','CNXMN','JPTYO'],
 'AX3':['IDJKT','SGSIN','MYPKG','CNSHA','KRPUS','JPYOK'],
 'AX4':['PHMNL','VNSGN','SGSIN','MYPGU','CNQDG','TWKEL'],
 'AX5':['MYKCH','SGSIN','VNHPH','CNSHK','TWKHH','JPOSA'],
 'AX6':['THBKK','VNDAD','SGSIN','IDJKT','CNSHA','KRINC'],
 'AX7':['CNXMN','HKHKG','VNHPH','MYPKG','IDJKT','PHCEB'],
 'AX8':['TWKEL','CNSHA','KRINC','JPTYO','SGSIN','THLCH'],
 'AX9':['KRPUS','CNQDG','TWKHH','PHMNL','SGSIN','IDSUB'],
 'BX1':['JPOSA','KRPUS','CNSHK','VNHPH','SGSIN','MYTPP'],
 'BX2':['IDSUB','SGSIN','THLCH','VNSGN','HKHKG','TWKHH'],
 'BX3':['PHCEB','PHMNL','CNSHK','MYKCH','SGSIN','THBKK']}
EQ=['20DC','40DC','40HQ'];factor={'20DC':1,'40DC':2,'40HQ':2}
rng=np.random.default_rng(SEED)
ports=sorted({p for v in SERVICES.values() for p in v});regions=sorted({p[:2] for p in ports})
thc=[];eqi=[]
for region in regions:
 for e in EQ:
  scale=1 if e=='20DC' else 1.65
  thc.append([region,e,round(rng.uniform(65,125)*scale,2),round(rng.uniform(65,130)*scale,2),'USD'])
for port in ports:
 for e in EQ:
  val=round(rng.normal(0,38)*(1 if e=='20DC' else 1.65),2)
  eqi.append([port,e,val,-val])
T=pd.DataFrame(thc,columns=['REGION','CNTR','OTHC','DTHC','CURRENCY']); E=pd.DataFrame(eqi,columns=['PORT','CNTR','EXPORT_EQI','IMPORT_EQI'])
T.to_csv(ROOT/'thc_tariff.csv',index=False);E.to_csv(ROOT/'eqi_master.csv',index=False)
e_map={(r.PORT,r.CNTR):r.EXPORT_EQI for r in E.itertuples()}
# One route per service/OD, all valid international forward port pairs.
svc_cost=[];svc_routes=[];rate=[];eqi_pairs=[];route_info=[]
for svc,rotation in SERVICES.items():
 for i,pol in enumerate(rotation[:-1]):
  for j in range(i+1,len(rotation)):
   pod=rotation[j]
   if pol[:2]==pod[:2]:continue
   # 15 pairs per service, multiple real-world-valid port codes, fictional service.
   routing=' > '.join(rotation[i:j+1]); ts_count=j-i-1
   transit=round((j-i)*3.2+3.5,1)
   for e in EQ:
    f=1 if e=='20DC' else 1.7
    o=round((35+rng.uniform(0,20))*f,2);d=round((35+rng.uniform(0,20))*f,2)
    ts=round(ts_count*(18+rng.uniform(0,9))*f,2)
    vc=round(o+d+ts,2)
    svc_cost.append([svc,pol,pod,e,routing,o,ts,d,vc,transit,'Synthetic / unverified'])
    svc_routes.append([svc,pol,pod,routing,0.0])
    eq=e_map[(pol,e)]-e_map[(pod,e)]
    rate.append([pol,pod,e,vc,round(eq,2),.20]);eqi_pairs.append(['2026Q4',pol,pod,e,round(eq,2)])
    route_info.append((svc,pol,pod,e,vc,eq,transit,rotation))
SC=pd.DataFrame(svc_cost,columns=['SVC','POL','POD','CNTR','ROUTING','ORIGIN_COST','TS_COST','DEST_COST','VC','TRANSIT_DAYS','CAPACITY_STATUS'])
SC.to_csv(ROOT/'service_costs.csv',index=False)
pd.DataFrame(svc_routes,columns=['SVC','POL','POD','ROUTING','VC_ADJ']).drop_duplicates().to_csv(ROOT/'service_routes.csv',index=False)
pd.DataFrame(rate,columns=['POL','POD','CNTR','VC','EQI','TARGET_MARGIN']).drop_duplicates(['POL','POD','CNTR']).to_csv(ROOT/'rates.csv',index=False)
pd.DataFrame(eqi_pairs,columns=['PERIOD','POL','POD','CNTR','EQI']).drop_duplicates(['PERIOD','POL','POD','CNTR']).to_csv(ROOT/'eqi.csv',index=False)
# Quote markets anchored to the same network; market-specific reference is generated independently.
market_keys=sorted({p[:2]+'-'+d[:2] for _,p,d,_,_,_,_,_ in route_info})
market_base={m:round(rng.uniform(200,410),2) for m in market_keys}
quote_rows=[]
# Each service/OD/equipment has 72 historical quote outcomes, not merely a market proxy.
for svc,pol,pod,e,vc,eq,transit,_ in route_info:
 market=pol[:2]+'-'+pod[:2]
 ref=round(market_base[market]*(1.65 if e!='20DC' else 1),2)
 for k in range(72):
  date=pd.Timestamp('2023-01-01')+pd.Timedelta(days=int(k*18.5))
  spot=int(rng.random()<.48);days=int(rng.integers(1,29));util=float(rng.uniform(.35,1.08))
  offered=round(ref*np.exp(rng.normal(0,.22)),2)
  z=.65-2.8*(offered/ref-1)+.35*(days/28)-.5*util-.35*spot-.2*transit/25+rng.normal(0,.16)
  accepted=int(rng.random()<1/(1+np.exp(-z)))
  quote_rows.append([date,market,svc,pol,pod,e,offered,ref,days,util,spot,transit,accepted])
Q=pd.DataFrame(quote_rows,columns=['DATE','MARKET','SVC','POL','POD','CNTR','OF','MARKET_REFERENCE_OF','DAYS_TO_ETD','UTILIZATION','SPOT','TRANSIT_DAYS','ACCEPTED'])
Q.to_csv(ROOT/'quotes.csv',index=False)
# 36 weekly voyages/service. Bookings and capacity share the same final cargo manifest.
ships=[];book=[];caps=[]
for svc,rotation in SERVICES.items():
 rows=[r for r in route_info if r[0]==svc]
 for k in range(156):
  etd=pd.Timestamp('2024-01-07')+pd.Timedelta(days=7*k)
  voyage=f'{svc}{etd:%y}{k+1:03d}N';bsa=int(rng.integers(170,270)); season=1+.15*np.sin(2*np.pi*(etd.month-1)/12)
  # Synthetic holiday disruptions: dates are actual lunar-new-year dates, effects are assumptions.
  cny={2024:"2024-02-10",2025:"2025-01-29",2026:"2026-02-17",2027:"2027-02-06"}
  delta=(etd-pd.Timestamp(cny[etd.year])).days
  holiday_factor=1.18 if -21<=delta<=-8 else (.67 if -7<=delta<=7 else (.88 if 8<=delta<=21 else 1.0))
  season*=holiday_factor
  pod_demand={p:0 for p in rotation[1:]};pod_value={p:[] for p in rotation[1:]}
  total=0
  for _,pol,pod,e,vc,eq,transit,_ in rows:
   # Small shipments per route each voyage, repeatable exact-route history.
   units=int(rng.poisson((1.3 if e=='20DC' else .7)*season))
   if units==0:units=1
   teu=units*factor[e]
   market=pol[:2]+'-'+pod[:2];of=round(market_base[market]*(1.65 if e!='20DC' else 1)*np.exp(rng.normal(0,.12)),2)
   mc3=round(of-vc-eq,2)
   ships.append([etd,svc,voyage,pol,pod,f'CLIENT-{int(rng.integers(1,180)):03d}',e,teu,of,mc3])
   pod_demand[pod]+=teu;pod_value[pod].append((mc3,teu))
   total+=teu
  for pod,dem in pod_demand.items():
   if dem==0:continue
   avg=sum(m*t for m,t in pod_value[pod])/sum(t for m,t in pod_value[pod])
   caps.append([svc,voyage,pod,dem,round(avg,2),bsa])
  # Snapshot curve grows on average, with small changes and nonzero booking.
  final=max(1,int(total*rng.uniform(.88,1.04)))
  for days,share in [(28,.38),(21,.51),(14,.68),(7,.83),(3,.94),(0,1.0)]:
   observed=max(1,int(final*share*rng.uniform(.92,1.08))) if days else final
   book.append([etd-pd.Timedelta(days=days),svc,voyage,days,observed,final,bsa])
pd.DataFrame(ships,columns=['DATE','SVC','VOYAGE','POL','POD','CUSTOMER','CNTR','TEU','OF','MC3']).to_csv(ROOT/'shipments.csv',index=False)
pd.DataFrame(book,columns=['SNAPSHOT_DATE','SVC','VOYAGE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU','BSA']).to_csv(ROOT/'bookings.csv',index=False)
pd.DataFrame(caps,columns=['SVC','VOYAGE','POD','DEMAND_TEU','MC_PER_TEU','BSA_TEU']).to_csv(ROOT/'capacity.csv',index=False)
pd.DataFrame([{'SVC':s,'ROTATION':' > '.join(r)} for s,r in SERVICES.items()]).to_csv(ROOT/'rotations.csv',index=False)
print('services',len(SERVICES),'routes',len(SC),'markets',len(market_keys),'quotes',len(Q),'shipments',len(ships),'bookings',len(book),'capacity',len(caps))
