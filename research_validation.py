"""Reproducible synthetic booking-event policy benchmark.

Research-informed sequential capacity control, NOT a replication of a particular paper.
Train on earlier voyages; compare policies on later, untouched voyages.
All events and demand are fictional; model quality on synthetic data does not prove live uplift.
"""
import numpy as np
import pandas as pd

ROTATIONS = {'AX1': ('SGSIN', 'MYPKG', 'VNHPH', 'CNSHK', 'TWKHH', 'KRPUS'), 'AX2': ('MYTPP', 'SGSIN', 'VNSGN', 'THLCH', 'CNXMN', 'JPTYO'), 'AX3': ('IDJKT', 'SGSIN', 'MYPKG', 'CNSHA', 'KRPUS', 'JPYOK'), 'AX4': ('PHMNL', 'VNSGN', 'SGSIN', 'MYPGU', 'CNQDG', 'TWKEL'), 'AX5': ('MYKCH', 'SGSIN', 'VNHPH', 'CNSHK', 'TWKHH', 'JPOSA'), 'AX6': ('THBKK', 'VNDAD', 'SGSIN', 'IDJKT', 'CNSHA', 'KRINC'), 'AX7': ('CNXMN', 'HKHKG', 'VNHPH', 'MYPKG', 'IDJKT', 'PHCEB'), 'AX8': ('TWKEL', 'CNSHA', 'KRINC', 'JPTYO', 'SGSIN', 'THLCH'), 'AX9': ('KRPUS', 'CNQDG', 'TWKHH', 'PHMNL', 'SGSIN', 'IDSUB'), 'BX1': ('JPOSA', 'KRPUS', 'CNSHK', 'VNHPH', 'SGSIN', 'MYTPP'), 'BX2': ('IDSUB', 'SGSIN', 'THLCH', 'VNSGN', 'HKHKG', 'TWKHH'), 'BX3': ('PHCEB', 'PHMNL', 'CNSHK', 'MYKCH', 'SGSIN', 'THBKK')}

def generate_events(seed=731, voyages_per_service=64):
    rng=np.random.default_rng(seed)
    rows=[]
    for svc, ports in ROTATIONS.items():
        for v in range(voyages_per_service):
            etd=pd.Timestamp('2023-01-01')+pd.Timedelta(days=7*v)
            season=1+.16*np.sin(2*np.pi*(etd.month-1)/12)
            shock=float(rng.lognormal(-.5*.17**2,.17))
            capacity=90+int(rng.integers(-10,11))
            bweight=capacity*15.5
            n=int(rng.poisson(105*season*shock))
            for j in range(n):
                i=int(rng.integers(0,len(ports)-1)); k=int(rng.integers(i+1,len(ports)))
                # More distant OD consumes more legs; do not imply all are direct services.
                teu=int(rng.choice([1,2],p=[.55,.45])); tons=float(teu*rng.uniform(6,18))
                days=int(rng.choice([28,21,14,10,7,5,3,1],p=[.07,.1,.14,.16,.19,.16,.12,.06]))
                segment=str(rng.choice(['Contract','Spot'],p=[.58,.42]))
                # MC independent of arrival time by construction; price varies by OD/segment.
                mc=float(max(-25,rng.normal(110 if segment=='Contract' else 145,53)*teu + 8*(k-i)))
                cancel=float(rng.random()) < (.06 if segment=='Contract' else .12)
                rows.append((svc,f'{svc}{v+1:04d}',str(etd.date()),days,j,ports[i],ports[k],i,k,teu,round(tons,2),round(mc,2),segment,cancel,capacity,bweight))
    return pd.DataFrame(rows,columns=['SVC','VOYAGE','ETD','DAYS_TO_ETD','REQUEST_ID','POL','POD','ORIGIN_INDEX','DEST_INDEX','TEU','WEIGHT_T','MC3','SEGMENT','CANCELLED','CAPACITY_TEU','CAPACITY_TONS'])


def _eligible(row, free_teu, free_weight):
    return all(free_teu[l]+1e-9>=row.TEU and free_weight[l]+1e-9>=row.WEIGHT_T for l in range(row.ORIGIN_INDEX,row.DEST_INDEX))


def _simulate(voyage, policy, parameters):
    g=voyage.sort_values(['DAYS_TO_ETD','REQUEST_ID'],ascending=[False,True])
    cap=float(g.CAPACITY_TEU.iloc[0]); wt=float(g.CAPACITY_TONS.iloc[0]); nlegs=len(ROTATIONS[g.SVC.iloc[0]])-1
    free_teu=np.full(nlegs,cap);free_weight=np.full(nlegs,wt)
    earned=0.;lifted=0.;accepted=0
    for r in g.itertuples(index=False):
        if r.MC3<=0 or not _eligible(r,free_teu,free_weight):continue
        mc_teu=r.MC3/r.TEU
        if policy=='MC3 threshold' and mc_teu<parameters['threshold']:continue
        if policy=='Dynamic capacity':
            # Capacity scarcity and remaining time drive a transparent, fitted hurdle.
            occupied=1-min(free_teu[l]/cap for l in range(r.ORIGIN_INDEX,r.DEST_INDEX))
            time_left=r.DAYS_TO_ETD/28.
            hurdle=parameters['threshold']*(.25+1.3*occupied)*time_left
            if mc_teu<hurdle:continue
        for l in range(r.ORIGIN_INDEX,r.DEST_INDEX):
            free_teu[l]-=r.TEU;free_weight[l]-=r.WEIGHT_T
        accepted+=1
        # Accepted bookings can cancel/no-show: no earnings, but no replacement assumed.
        if not r.CANCELLED:earned+=r.MC3;lifted+=r.TEU
    return {'MC3':earned,'LIFTED_TEU':lifted,'ACCEPTED':accepted,'CAPACITY_TEU':cap}


def evaluate_policies(events, train_fraction=.7):
    required={'SVC','VOYAGE','ETD','DAYS_TO_ETD','REQUEST_ID','POL','POD','ORIGIN_INDEX','DEST_INDEX','TEU','WEIGHT_T','MC3','SEGMENT','CANCELLED','CAPACITY_TEU','CAPACITY_TONS'}
    if not required.issubset(events.columns):raise ValueError(f'Missing event columns: {sorted(required-set(events.columns))}')
    if not .5<=train_fraction<=.85:raise ValueError('Invalid train fraction')
    allrows=[]; folds=[]
    for svc,g in events.groupby('SVC'):
        voyages=g[['VOYAGE','ETD']].drop_duplicates().sort_values('ETD')
        cutoff=int(len(voyages)*train_fraction)
        if cutoff<12 or len(voyages)-cutoff<5:raise ValueError('Not enough chronological voyages')
        train_ids=set(voyages.VOYAGE.iloc[:cutoff]);test_ids=set(voyages.VOYAGE.iloc[cutoff:])
        train=g[g.VOYAGE.isin(train_ids)];test=g[g.VOYAGE.isin(test_ids)]
        # Train-only MC3 threshold, independent of test outcomes.
        positive=train[train.MC3>0]
        threshold=float(np.quantile(positive.MC3/positive.TEU,.4)) if len(positive) else 0.
        pars={'threshold':threshold}
        folds.append({'Service':svc,'Train voyages':len(train_ids),'Holdout voyages':len(test_ids),'Threshold USD/TEU':threshold})
        for voyage, vg in test.groupby('VOYAGE'):
            for policy in ('FCFS','MC3 threshold','Dynamic capacity'):
                res=_simulate(vg,policy,pars)
                allrows.append({'Service':svc,'Voyage':voyage,'Policy':policy,**res})
    detail=pd.DataFrame(allrows)
    summary=detail.groupby('Policy',as_index=False).agg(Expected_MC3=('MC3','mean'),Total_MC3=('MC3','sum'),Voyages=('Voyage','count'),Mean_Lifted_TEU=('LIFTED_TEU','mean'))
    risk=[]
    for policy,g in detail.groupby('Policy'):
        vals=g.MC3.to_numpy()
        risk.append({'Policy':policy,'P10_MC3':float(np.quantile(vals,.1)),'CVaR10_MC3':float(vals[vals<=np.quantile(vals,.1)].mean())})
    summary=summary.merge(pd.DataFrame(risk),on='Policy')
    pivot=detail.pivot(index=['Service','Voyage'],columns='Policy',values='MC3')
    diff=(pivot['Dynamic capacity']-pivot['FCFS']).to_numpy()
    return {'summary':summary,'detail':detail,'folds':pd.DataFrame(folds),
            'mean_gain_vs_fcfs':float(diff.mean()),'win_rate':float((diff>0).mean()),
            'loss_rate':float((diff<0).mean()),'paired_differences':diff,
            'train_fraction':train_fraction,'n_holdout_voyages':len(diff)}
