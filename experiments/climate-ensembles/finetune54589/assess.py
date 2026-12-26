from tune import *
from run_ensemble import compute_metrics,fit_temperature,tune_alpha,paired_stats
n=1557
v=x['y_val']
@t.inference_mode()
def infer():
    assert load(W/'resume.pt')['next']==853
    model=Tune().eval()
    guard(True)
    t.cuda.set_per_process_memory_fraction(.32)
    model.cuda()
    final=load(W/'final.pt')
    assert final['sha']==x['sha'] and final['images']==54589
    model.restore(final['model'])
    tic=time.time()
    digest=hashlib.sha256((W/'final.pt').read_bytes()).hexdigest()
    logits=[]
    for i in range(0,len(ev),256):
        name=W/f'tta_{i}.pt'
        if not name.exists():
            pieces=[]
            for j,(small,big) in enumerate(batches(ev[i:i+256],12,[252,308])):
                if j%6==0:guard()
                a,b=norm(small),norm(big)
                pieces.append(t.stack([model(u).cpu() for u in [a,a.flip(3),b,b.flip(3)]]))
            z=t.cat(pieces,1)
            assert t.isfinite(z).all()
            save(dict(ids=ids[i:i+256],digest=digest,z=z),name)
            log('TTA',i+z.size(1),round(time.time()-tic,1))
        part=load(name)
        assert part['ids']==ids[i:i+256] and part['digest']==digest
        logits.append(part['z'])
    save(dict(ids=ids,digest=digest,z=t.cat(logits,1)),W/'scores.pt')
def report():
    tuned=load(W/'scores.pt')
    assert tuned['ids']==ids and tuned['digest']==hashlib.sha256((W/'final.pt').read_bytes()).hexdigest()
    d=tuned['z']
    chunks=[load(O/f'batch{i}.pt') for i in range(0,len(ids),256)]
    assert sum([r['ids'] for r in chunks],[])==ids
    base=t.stack([t.cat([x[k+'_'+s+'_logits'] for s in ['val','test']]) for k in ('conv','dino')])
    c,old=t.cat([base[None],t.cat([r['z'] for r in chunks],2)]).unbind(1)
    assert d.shape==c.shape==(4,2457,5)
    def fit(a,b):
        tc=fit_temperature(a[:n],v)
        td=fit_temperature(b[:n],v)
        w=tune_alpha(a[:n]/tc,b[:n]/td,v,False)[0]
        return [tc,td,w]
    def blend(a,b,params):
        tc,td,w=params
        return w*(a/tc)+(1-w)*(b/td)
    temp=json.loads((E/'metrics.json').read_text('utf8'))['temperatures']
    frozen=[temp['T_conv'],temp['T_dino'],.45]
    A,B=c.mean(0),d.mean(0)
    params=fit(c[0],d[0])
    alt=fit(A,B)
    conf=dict(frozen=frozen,primary=params,tta_calibration=alt,classes=x['classes'],manifest=x['sha'],digest=tuned['digest'])
    (W/'calibration.json').write_text(json.dumps(conf,indent=2),'utf8')
    logits={'冻结 DINO 原图':old[0],'微调 DINO 原图':d[0],'冻结 DINO 四视图':old.mean(0),'微调 DINO 四视图':B,
            '冻结融合原图':blend(c[0],old[0],frozen),'微调融合原图':blend(c[0],d[0],params),
            '冻结融合四视图':blend(A,old.mean(0),frozen),'微调融合四视图':blend(A,B,params),
            '微调融合四视图（四视图校准）':blend(A,B,alt)}
    ref=logits['冻结融合四视图'][n:].argmax(1).numpy()
    y=x['y_test'].numpy()
    seq=np.unique([rows[i]['sequence'] for i in ev[n:]],return_inverse=True)[1]
    results={}
    for k,s in logits.items():
        p=s.argmax(1).numpy()
        val=compute_metrics(v.numpy(),p[:n],x['classes'])
        q=compute_metrics(y,p[n:],x['classes'])
        stat=paired_stats(y,ref,p[n:],seq)
        results[k]=dict(val=val,test=q,paired=stat)
        print(k,q['correct'],stat['mcnemar_p'])
    (W/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__':
    if '--report' not in sys.argv:infer()
    report()
