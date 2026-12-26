from pathlib import Path
import sys
F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'tta54589'))
from extract import *
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sys.path.insert(0,str(F.parent))
from inputs import audit
rows=audit(P)
keys=[r['id'] for r in rows]
loc={k:i for i,k in enumerate(keys)}
tr=[i for i,r in enumerate(rows) if r['用途']=='train']
ev=[loc[k] for k in ids]
assert len(tr)==54589 and len(set(tr+ev))==len(loc)==len(rows)==57046
assert [rows[i]['用途'] for i in ev]==['val']*1557+['test_T']*900
@t.inference_mode()
def main():
    from torchvision.models import convnext_tiny
    guard(True)
    t.cuda.set_per_process_memory_fraction(.28)
    model=convnext_tiny(weights=None,num_classes=5)
    model.load_state_dict(load(C/'best.pt'))
    model.classifier[-1]=t.nn.Identity()
    model.eval().cuda()
    start=time.time()
    def prep(i):
        with Image.open(P/rows[i]['图片路径']) as im:
            im=im.convert('RGB')
            return [np.array(im.resize((2*h,h),Image.Resampling.BILINEAR)) for h in sizes]
    def norm(a):
        b=t.from_numpy(np.stack(a)).cuda().permute(0,3,1,2).float()/255
        return (b-b.new_tensor([.485,.456,.406])[None,:,None,None])/b.new_tensor([.229,.224,.225])[None,:,None,None]
    def write(file,idx,views):
        if file.exists():return
        pieces=[]
        for i in range(0,len(idx),32 if not views else 8):
            if i%256==0 or (views and i%64==0):guard()
            arrays=[norm(b) for b in zip(*pool.map(prep,idx[i:i+(8 if views else 32)]))]
            if not views:pieces.append(model(arrays[0]).cpu())
            else:
                zz=[]
                for a,b in [(arrays[0].flip(3),arrays[1].flip(3)),(arrays[2],arrays[3]),(arrays[2].flip(3),arrays[3].flip(3))]:
                    with t.autocast('cuda',dtype=t.float16):z=dino(b).last_hidden_state
                    zz.append(t.cat([model(a),z[:,0].float(),z[:,1:].float().mean(1)],1).cpu())
                pieces.append(t.stack(zz))
        u=t.cat(pieces,1 if views else 0)
        assert t.isfinite(u).all()
        t.save(dict(sha=x['sha'],idx=idx,u=u),file)
        print(file.name,round(time.time()-start,1),round(t.cuda.max_memory_reserved()/2**20),flush=True)
    with ThreadPoolExecutor(3) as pool:
        sizes=[128]
        for i in range(0,len(rows),2048):write(F/f'conv{i}.pt',list(range(i,min(i+2048,len(rows)))),False)
        from transformers import Dinov2Model
        sys.path.insert(0, str(D.parent))
        from inputs import pin
        pin(D)
        dino,info=Dinov2Model.from_pretrained(D,use_safetensors=True,local_files_only=True,output_loading_info=True)
        assert not any(info.values())
        guard()
        dino.eval().cuda()
        sizes=[128,252,160,308]
        for i in range(0,len(ev),256):write(F/f'views{i}.pt',ev[i:i+256],True)
if __name__=='__main__':main()
