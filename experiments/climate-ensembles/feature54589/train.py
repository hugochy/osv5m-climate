from features import *
from torch import nn
from torch.nn.functional import normalize,cross_entropy
from run_ensemble import compute_metrics,paired_stats
classes=x['classes']
N=1557
def combined():
    oldfile=P/'data/original/osv5m_data/comparison.csv'
    old={r['id']:i for i,r in enumerate(read(oldfile))}
    prev=load(D/'fusion.pt')
    assert prev['sha']==hashlib.sha256(oldfile.read_bytes()).hexdigest()
    data=t.empty(len(keys),2304)
    ix=[i for i,k in enumerate(keys) if k in old]
    data[ix,768:]=prev['x'][[old[keys[i]] for i in ix]]
    new=[i for i,k in enumerate(keys) if k not in old]
    assert len(new)==45872
    for i in range(0,len(new),2048):
        b=load(D/f'expanded/block_{i}.pt')
        assert b['sha']==x['sha'] and b['idx']==new[i:i+2048]
        data[b['idx'],768:]=b['x']
    for i in range(0,len(keys),2048):
        b=load(F/f'conv{i}.pt')
        assert b['sha']==x['sha'] and b['idx']==list(range(i,min(len(rows),i+2048)))
        data[i:i+2048,:768]=b['u']
    assert t.isfinite(data).all()
    return data
def unit(data):
    c,d=data.split([768,1536],-1)
    assert min(c.norm(dim=-1).min(),d.norm(dim=-1).min())>0
    return t.cat([normalize(c,dim=-1),normalize(d,dim=-1)],-1)
def inputs():
    data=combined()
    views=[]
    old=[]
    for i in range(0,len(ev),256):
        b=load(F/f'views{i}.pt')
        r=load(O/f'batch{i}.pt')
        assert b['sha']==x['sha'] and b['idx']==ev[i:i+256] and r['ids']==ids[i:i+256]
        views.append(b['u'])
        old.append(r['z'])
    views=t.cat([data[ev][None],t.cat(views,1)])
    ch=load(C/'best.pt')
    dh=load(D/'expanded/expanded_fusion.pt')['head']
    a=nn.functional.linear(views[:,:,:768],ch['classifier.2.weight'],ch['classifier.2.bias'])
    b=nn.functional.linear(normalize(views[:,:,768:],dim=-1),dh['weight'],dh['bias'])
    orig=t.stack([t.cat([x[f'{k}_val_logits'],x[f'{k}_test_logits']]) for k in ('conv','dino')])
    ref=t.cat([orig[None],t.cat(old,2)])
    err=(t.stack([a,b],1)-ref).abs()
    print('Mean and maximum absolute logit errors:',err.mean((2,3)),err.amax((2,3)),flush=True)
    assert err.mean()<.01 and err.max()<.25
    return unit(data[tr]),unit(views)
def metric(z,y):
    return compute_metrics(y.numpy(),z.argmax(-1).cpu().numpy(),classes)
def fit():
    train,views=inputs()
    labels=t.tensor([classes.index(rows[i]['五类']) for i in tr])
    assert labels.bincount().tolist()==[14325,13595,13450,12874,345]
    y=x['y_val']
    guard(True)
    t.cuda.set_per_process_memory_fraction(.28)
    X=train.cuda()
    V=views[:,:N].cuda()
    Y=labels.cuda()
    weights=len(Y)/(5*Y.bincount().float())
    scores=[]
    winners={}
    def check(kind,model,cfg):
        with t.no_grad():
            s=model.eval()(V).mean(0).cpu()
            m=metric(s,y)
            k=(m['correct'],m['macro_f1'],-cross_entropy(s,y).item())
            scores.append([kind,cfg,k])
            if kind not in winners or k>winners[kind][0]:
                winners[kind]=(k,cfg,{key:w.detach().cpu().clone() for key,w in model.state_dict().items()})
    for scale in [1.,.35,.1]:
        for reg in [.0001,.00001,.000003,.000001]:
            guard()
            head=net('linear',scale).cuda()
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            opt=t.optim.LBFGS(head[-1].parameters(),max_iter=180,history_size=25,line_search_fn='strong_wolfe')
            # Scaling the two branches changes their relative L2 penalties.
            def closure():
                opt.zero_grad()
                w=head[-1].weight
                loss=cross_entropy(head[-1](X),Y,weight=weights)+.5*reg*((w[:,:768]/scale).square().sum()+w[:,768:].square().sum())
                loss.backward()
                return loss
            opt.step(closure)
            check('linear',head,dict(scale=scale,reg=reg))
            print(scores[-1],flush=True)
    for scale in [1.,.35,.1]:
        t.manual_seed(54589)
        head=net('mlp',scale).cuda()
        opt=t.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
        for epoch in range(1,17):
            if epoch%4==1:guard()
            head.train()
            for ix in t.randperm(len(X),device='cuda').split(512):
                opt.zero_grad()
                loss=cross_entropy(head(X[ix]),Y[ix],weight=weights)
                loss.backward()
                opt.step()
            check('mlp',head,dict(scale=scale,epoch=epoch))
        print('MLP',scale,winners['mlp'][:2],flush=True)
    best=max(winners,key=lambda k:winners[k][0])
    t.save(dict(sha=x['sha'],classes=classes,winners=winners,best=best),F/'heads.pt')
    (F/'selection.json').write_text(json.dumps(dict(best=best,candidates=scores),indent=2),'utf8')
    print('Selected',best,winners[best][:2],t.cuda.max_memory_reserved()/2**20,flush=True)
    return views
class Scale(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.scale=scale
    def forward(self,x):
        return t.cat([x[...,:768]*self.scale,x[...,768:]],-1)
def net(kind,scale):
    if kind=='linear':return nn.Sequential(nn.Linear(2304,5))
    return nn.Sequential(Scale(scale),nn.Dropout(.25),nn.Linear(2304,256),nn.GELU(),nn.Dropout(.4),nn.Linear(256,5))
if __name__=='__main__':
    from feature_report import report
    report(fit())
