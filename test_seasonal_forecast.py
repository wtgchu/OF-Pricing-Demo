import pandas as pd
from seasonal_forecast import predict, backtest, season_group

def fixture():
    rows=[]
    for k in range(55):
        etd=pd.Timestamp('2024-01-07')+pd.Timedelta(days=7*k)
        days=14
        rows.append([etd-pd.Timedelta(days=days),'AX1',f'V{k}',days,100,150+k%10,200])
    return pd.DataFrame(rows,columns=['SNAPSHOT_DATE','SVC','VOYAGE','DAYS_TO_ETD','BOOKED_TEU','FINAL_TEU','BSA'])

def test_cny():
    assert season_group('2025-01-20')=='Pre-CNY'
    assert season_group('2025-01-29')=='CNY week'
    assert season_group('2025-02-08')=='Post-CNY'

def test_strict_time_no_leakage():
    df=fixture();asof=pd.Timestamp('2024-11-10')
    a=predict(df,'AX1',14,100,asof)
    future=df.copy();future.loc[future.SNAPSHOT_DATE>asof,'FINAL_TEU']=999999
    b=predict(future,'AX1',14,100,asof)
    assert a['forecast']==b['forecast']

def test_walkforward():
    x=backtest(fixture(),'AX1',14)
    assert x['n']>0
    assert 0<=x['coverage']<=1
