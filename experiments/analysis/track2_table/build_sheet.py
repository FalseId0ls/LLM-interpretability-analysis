import pandas as pd, json, math, re
d=pd.read_csv('t2_all.csv')
T=['cs','el','fa','mt','no','sw','th','tr','uk','vi']
d=d[d[T].notna().any(axis=1)].copy()
d.loc[d.run=='proj16_nb','параметры']='проекция L16 + оси против соседей'
d['параметры']=d['параметры'].str.replace(r'β([\d.]+) \(([^)]*)\)', r'β\1 (соседи: \2)', regex=True)
order={'бейзлайн':0,'итог':1,'night':2,'sweep2':3,'vocab':4,'sweep3':5,'sweep4':6,'sweep5':7,'sweep6':8}
d['o']=d.stage.map(order)
out={}
for m in ['Llama','tiny-aya']:
    x=d[d.model==m].sort_values('o',kind='stable')
    rows=[]
    for i,(_,r) in enumerate(x.iterrows()):
        rn=5+i
        rows.append([r['параметры']]+[None if pd.isna(r[t]) else round(float(r[t]),4) for t in T]
                    +[f'=IF(COUNT(B{rn}:K{rn})=10,AVERAGE(B{rn}:K{rn}),"")', int(r.tokens), r.stage, r.run])
    out[m]=rows
    print(m,len(rows))
json.dump(out,open('rows.json','w'),ensure_ascii=False)
for m in out:
    for r in out[m]: print(m, r[0])
