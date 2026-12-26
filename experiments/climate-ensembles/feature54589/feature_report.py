from train import *
@t.no_grad()
def report(views):
    h=load(F/'heads.pt')
    assert h['sha']==x['sha'] and h['classes']==classes
    truth=x['y_test']
    chunks=[load(O/f'batch{i}.pt') for i in range(0,len(ids),256)]
    assert sum([part['ids'] for part in chunks],[])==ids
    raw=t.stack([x[k+'_test_logits'] for k in ('conv','dino')])
    augmented=t.cat([part['z'] for part in chunks],2)[:,:,N:]
    all_views=t.cat([raw[None],augmented])
    settings=json.loads((O/'results.json').read_text('utf8'))
    def old(name):
        cfg=settings[name]
        c,d=all_views[cfg['views']].mean(0)
        a,b=cfg['T']
        w=cfg['conv']
        return (w*(c/a)+(1-w)*(d/b)).argmax(1)
    ref=old('双尺度加翻转')
    seq=np.unique([rows[i]['sequence'] for i in ev[N:]],return_inverse=True)[1]
    base=json.loads((O/'results.json').read_text('utf8'))
    results={}
    pick=h['best']+'_tta'
    def add(name,pred,m):
        val=m['accuracy']
        q=compute_metrics(truth.numpy(),pred.numpy(),classes)
        s=paired_stats(truth.numpy(),ref.numpy(),pred.numpy(),seq)
        results[name]=dict(val=m,test=q,paired=s)
        print(name,round(val,5),q['correct'],round(q['macro_f1'],5),s['wrong_to_right'],s['right_to_wrong'],flush=True)
    add('原 Logits 融合',old('原图'),base['原图']['val'])
    add('原 Logits 融合 + TTA',ref,base['双尺度加翻转']['val'])
    for kind,(rank,cfg,state) in h['winners'].items():
        head=net(kind,cfg['scale'])
        head.load_state_dict(state)
        z=head.eval()(views)
        for suffix,s in [('_orig',z[0]),('_tta',z.mean(0))]:
            m=metric(s[:N],x['y_val'])
            if suffix=='_tta':assert m['correct']==rank[0]
            add(kind+suffix,s[N:].argmax(1),m)
    (F/'results.json').write_text(json.dumps(dict(selected=pick,results=results),ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__':report(inputs()[1])
