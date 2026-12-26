import sys
from pathlib import Path
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'feature54589'))
from features import *
from transformers import Dinov2Model
from torch import nn
import torch.nn.functional as fn
from contextlib import nullcontext
def log(*args):
    msg=' '.join(map(str,args))
    print(msg,flush=True)
    with (W/'run.log').open('a',encoding='utf8') as f: print(msg,file=f)
def save(obj,path):
    tmp=path.with_suffix('.tmp')
    t.save(obj,tmp)
    tmp.replace(path)
labels=t.tensor([x['classes'].index(r['五类']) if r['用途']!='test_T' else -1 for r in rows])
assert t.equal(labels[ev[:1557]], x['y_val']) and (labels[tr]>=0).all()
class Tune(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(D.parent))
        from inputs import pin
        pin(D)
        m,info=Dinov2Model.from_pretrained(D,use_safetensors=True,local_files_only=True,output_loading_info=True)
        assert not any(info.values())
        self.m=m.requires_grad_(False)
        m.encoder.layer[-2:].requires_grad_(True)
        m.layernorm.requires_grad_(True)
        self.head=nn.Linear(1536,5)
        ck=load(D/'expanded/expanded_fusion.pt')
        assert ck['sha']==x['sha'] and ck['classes']==x['classes'] and ck['train_count']==len(tr)
        self.head.load_state_dict(ck['head'])
    def forward(self,b):
        with t.autocast('cuda',dtype=t.float16):
            z=self.m(b).last_hidden_state
        f=t.cat([z[:,0].float(),z[:,1:].float().mean(1)],1)
        return self.head(fn.normalize(f,dim=1))
    def weights(self):
        return {k:v.detach().cpu() for k,v in self.named_parameters() if v.requires_grad}
    def restore(self,state):
        assert set(state)=={k for k,v in self.named_parameters() if v.requires_grad}
        self.load_state_dict(state,strict=False)
def decode(i,hs):
    with Image.open(P/rows[i]['图片路径']) as im:
        im=im.convert('RGB')
        return [np.array(im.resize((h*2,h),Image.Resampling.BILINEAR)) for h in hs]
def batches(idx,size,hs):
    with ThreadPoolExecutor(3) as pool:
        def submit(i):return [pool.submit(decode,j,hs) for j in idx[i:i+size]]
        pending=submit(0)
        for i in range(0,len(idx),size):
            group=pending
            pending=submit(i+size)
            yield [t.from_numpy(np.stack(v)).cuda().permute(0,3,1,2) for v in zip(*(f.result() for f in group))]
def norm(b):
    b=b.float()/255
    return (b-b.new_tensor([.485,.456,.406])[None,:,None,None])/b.new_tensor([.229,.224,.225])[None,:,None,None]
@t.no_grad()
def validate(model):
    model.eval()
    out=[]
    for i,(b,) in enumerate(batches(ev[:1557],16,[252])):
        if i%24==0:guard()
        out.append(model(norm(b)).cpu())
    s=t.cat(out)
    model.train()
    return (int((s.argmax(1)==x['y_val']).sum()),-float(fn.cross_entropy(s,x['y_val'])))
def train():
    t.manual_seed(54589)
    model=Tune()
    guard(True)
    t.cuda.set_per_process_memory_fraction(.38)
    model.cuda().train()
    layers=[v for v in model.m.parameters() if v.requires_grad]
    opt=t.optim.AdamW([dict(params=layers,lr=1e-5),dict(params=model.head.parameters(),lr=.002)],weight_decay=.01,fused=True)
    scaler=t.amp.GradScaler('cuda',init_scale=1024)
    y=labels.cuda()
    weight=(len(tr)/(5*y[tr].bincount().float())).sqrt()
    idx=[tr[i] for i in t.randperm(len(tr),generator=t.Generator().manual_seed(54589)).tolist()]
    flip=t.rand(len(idx),generator=t.Generator().manual_seed(42))<.5
    import math
    step=64
    steps=math.ceil(len(idx)/step)
    start=0
    best=(-1,-1e9)
    path=W/'resume.pt'
    if path.exists():
        ck=load(path)
        assert ck['sha']==x['sha']
        model.restore(ck['model'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scale'])
        start,best=ck['next'],ck['best']
        del ck
    log('GPU',t.cuda.get_device_name(),'parameters',sum(p.numel() for p in model.parameters() if p.requires_grad),'start',start,'of',steps)
    tic=time.time()
    def checkpoint(n):
        save(dict(sha=x['sha'],model=model.weights(),opt=opt.state_dict(),scale=scaler.state_dict(),next=n,best=best),path)
    if start==steps:return
    stream=iter(batches(idx[start*step:],16,[252]))
    for j in range(start,steps):
        if j%4==0:guard()
        factor=min(1.,(j+1)/50)*(.1+.9*(1+math.cos(math.pi*j/steps))/2)
        for group,base in zip(opt.param_groups,[1e-5,.002]): group['lr']=base*factor
        opt.zero_grad(set_to_none=True)
        a=j*step
        end=min(a+step,len(idx))
        total=weight[y[idx[a:end]]].sum()
        for i in range(a,end,16):
            b,=next(stream)
            b=t.where(flip[i:i+len(b)].cuda()[:,None,None,None],b.flip(3),b)
            s=model(norm(b))
            loss=fn.cross_entropy(s,y[idx[i:i+len(b)]],weight=weight,reduction='sum')/total
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad=nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
        scaler.step(opt)
        scaler.update()
        if j==start or (j+1)%64==0 or j+1==steps:
            log('images',end,'seconds',round(time.time()-tic,1),'grad',round(float(grad),3),'scale',scaler.get_scale(),'peakMiB',round(t.cuda.max_memory_reserved()/2**20))
        if j+1 in [steps*k//4 for k in range(1,5)]:
            rank=validate(model)
            log('validation',end,rank)
            if rank>best:
                best=rank
                save(dict(sha=x['sha'],classes=x['classes'],model=model.weights(),images=end,rank=rank),W/'best.pt')
            checkpoint(j+1)
        elif (j+1)%128==0:checkpoint(j+1)
    save(dict(sha=x['sha'],model=model.weights(),images=len(tr)),W/'final.pt')
    log('complete',len(tr),best)
if __name__=='__main__':train()
