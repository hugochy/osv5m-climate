from pathlib import Path
import sys,os,subprocess,csv,json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
O=Path(__file__).resolve().parent
R=O.parent
P=R/'osv5m-climate'
C=P/'runs/expanded54589'
D=R/'dino_base'
E=R/'ensemble_convnext_dinobase'
sys.path[:0]=[str(E)]
os.environ['HF_HUB_OFFLINE']='1'
import torch as t,numpy as np
from PIL import Image
t.set_num_threads(2)
load=lambda f:t.load(f,weights_only=True,map_location='cpu')
x=load(E/'val_test_logits.pt')
assert hashlib.sha256((C/'manifest.csv').read_bytes()).hexdigest()==x['sha']
ids=x['val_ids']+x['test_ids']
assert len(set(ids))==2457
def guard(start=False):
    mem,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits','-i','0'],text=True).split(','))
    if mem-t.cuda.memory_reserved()/1048576>3500 or (start and util>35): raise SystemExit('GPU busy, yielding')
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True,errors='replace')
    for line in procs.splitlines():
        if 'python' in line.lower() and int(line.split(',')[0])!=os.getpid(): raise SystemExit('other GPU python detected')
@t.inference_mode()
def extract():
    from torchvision.models import convnext_tiny
    from transformers import Dinov2Model
    rows={r['id']:r for r in csv.DictReader((C/'manifest.csv').open(encoding='utf-8-sig')) if r['用途'] in ['val','test_T']}
    assert all(rows[k]['五类']==x['classes'][y] for k,y in zip(ids,t.cat([x['y_val'],x['y_test']])))
    cfg=json.loads((C/'config.json').read_text('utf-8-sig'))
    conv=convnext_tiny(weights=None,num_classes=5)
    conv.load_state_dict(load(C/'best.pt'))
    sys.path.insert(0, str(D.parent))
    from inputs import pin
    pin(D)
    dino,info=Dinov2Model.from_pretrained(D,use_safetensors=True,local_files_only=True,output_loading_info=True)
    assert not any(info.values())
    head=t.nn.Linear(1536,5)
    ck=load(D/'expanded/expanded_fusion.pt')
    assert ck['classes']==x['classes']==cfg['classes']
    head.load_state_dict(ck['head'])
    guard(True)
    t.cuda.set_per_process_memory_fraction(.28)
    conv.eval().cuda()
    dino.eval().cuda()
    print(t.cuda.get_device_name(),flush=True)
    def read(i):
        with Image.open(P/rows[i]['图片路径']) as im:
            im=im.convert('RGB')
            return [np.array(im.resize((2*h,h),Image.Resampling.BILINEAR)) for h in (128,252,160,308)]
    def forward(b,j):
        b=b.cuda().permute(0,3,1,2).float()/255
        b=(b-b.new_tensor([.485,.456,.406])[None,:,None,None])/b.new_tensor([.229,.224,.225])[None,:,None,None]
        if j==0:return conv(b).cpu()
        with t.autocast('cuda',dtype=t.float16):
            z=dino(b).last_hidden_state
        return head(t.nn.functional.normalize(t.cat([z[:,0].float(),z[:,1:].float().mean(1)],1).cpu(),dim=1))
    start=time.time()
    with ThreadPoolExecutor(2) as pool:
        for off in range(0,len(ids),256):
            file=O/f'batch{off}.pt'
            if file.exists():continue
            chunks=[]
            for i in range(off,min(off+256,len(ids)),8):
                if i%64==0:guard()
                batch=[t.from_numpy(np.stack(b)) for b in zip(*pool.map(read,ids[i:i+8]))]
                if i==0:
                    for j,k in enumerate(['conv','dino']):
                        z=forward(batch[j],j)
                        orig=x[k+'_val_logits'][:len(z)]
                        print(k,'mean error',float((z-orig).abs().mean()),flush=True)
                        assert t.allclose(z,orig,atol=.15)
                chunks.append(t.stack([t.stack([forward(batch[s+j].flip(2) if flip else batch[s+j],j) for j in range(2)]) for s,flip in [(0,True),(2,False),(2,True)]]))
            out=t.cat(chunks,2)
            assert t.isfinite(out).all()
            t.save(dict(ids=ids[off:off+256],z=out),file)
            print(off+out.shape[2],round(time.time()-start,1),'seconds',round(t.cuda.max_memory_reserved()/1048576),'MiB',flush=True)
if __name__=='__main__':extract()
