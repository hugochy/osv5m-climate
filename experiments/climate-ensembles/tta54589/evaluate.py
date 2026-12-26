from extract import O,E,x,t,np,ids,load,csv,json
from run_ensemble import compute_metrics,fit_temperature,tune_alpha,paired_stats
from extract import C
t.set_num_threads(1)
parts=[load(O/f'batch{i}.pt') for i in range(0,len(ids),256)]
assert sum([p['ids'] for p in parts],[])==ids
z=t.cat([p['z'] for p in parts],2)
base=t.stack([t.cat([x[k+'_'+split+'_logits'] for split in ['val','test']]) for k in ['conv','dino']])
z=t.cat([base[None],z])
assert z.shape==(4,2,2457,5)
m=json.loads((E/'metrics.json').read_text('utf8'))
tc,td=[m['temperatures'][k] for k in ['T_conv','T_dino']]
v=x['y_val']
n=len(v)
classes=x['classes']

settings={}
for name,idx in [('原图',[0]),('水平翻转',[0,1]),('双尺度',[0,2]),('双尺度加翻转',[0,1,2,3])]:
    c,d=z[idx,:,:n].mean(0)
    for tune in ([False,True] if len(idx)>1 else [False]):
        k=name+('（重校准）' if tune else '')
        if tune:
            a,b=fit_temperature(c[:n],v),fit_temperature(d[:n],v)
            w=tune_alpha(c[:n]/a,d[:n]/b,v,False)[0]
        else:a,b,w=tc,td,.45
        s=w*(c/a)+(1-w)*(d/b)

        val=compute_metrics(v.numpy(),s[:n].argmax(1).numpy(),classes)
        settings[k]=dict(views=idx,T=[a,b],conv=w,val=val,nll=t.nn.functional.cross_entropy(s[:n],v).item())
def rank(k):
    r=settings[k]
    return (r['val']['correct'],r['val']['macro_f1'],-r['nll'])
primary=max([k for k in settings if k!='原图' and '重校准' not in k],key=rank)
secondary=max([k for k in settings if '重校准' in k],key=rank)
(O/'selection.json').write_text(json.dumps(dict(primary=primary,secondary=secondary,settings=settings),ensure_ascii=False,indent=2),'utf8')
y=x['y_test'].numpy()
rows={r['id']:r['sequence'] for r in csv.DictReader((C/'manifest.csv').open(encoding='utf-8-sig')) if r['用途']=='test_T'}
seq=np.unique([rows[i] for i in ids[n:]],return_inverse=True)[1]
scores={}
for k,r in settings.items():
    c,d=z[r['views'],:,n:].mean(0)
    a,b=r['T']
    w=r['conv']
    scores[k]=(w*(c/a)+(1-w)*(d/b)).argmax(1).numpy()
ref=scores['原图']
for k,p in scores.items():
    settings[k]['test']=compute_metrics(y,p,classes)
    settings[k]['paired']=paired_stats(y,ref,p,seq)
    print(k,settings[k]['test']['correct'],settings[k]['paired']['mcnemar_p'])
(O/'results.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),'utf8')
