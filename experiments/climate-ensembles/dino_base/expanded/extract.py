from pathlib import Path
import sys,hashlib,time,json,subprocess
from concurrent.futures import ThreadPoolExecutor
O=Path(__file__).resolve().parent
D=O.parent
sys.path.insert(0,str(D))
import probe_base as pb
from probe import R,torch,np,classes,read,image,normalize,wait
side=R/'runs/expanded54589'
manifest=side/'manifest.csv'
sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
assert sha==json.loads((side/'config.json').read_text(encoding='utf-8-sig'))['split_sha256']=='203b9cdd44c6453b5db2792f07c3afea9dedcf18c4069ebf1376979876282b17'
sys.path.insert(0,str(D.parent))
from inputs import audit
rows=audit(R)
ids=[r['id'] for r in rows]
assert len(rows)==len(set(ids))==57046
old={r['id']:i for i,r in enumerate(pb.rows)}
new=[i for i,r in enumerate(rows) if r['id'] not in old]
assert len(new)==45872 and all(rows[i]['用途']=='train' for i in new)
for r in rows:
 if r['id'] in old: assert r==pb.rows[old[r['id']]]
train,val,test=[torch.tensor([r['用途']==k for r in rows]) for k in ('train','val','test_T')]
assert [int(m.sum()) for m in (train,val,test)]==[54589,1557,900]
sets=[{r['sequence'] for r in rows if r['用途']==k} for k in ('train','val','test_T')]
assert not any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
y=torch.tensor([classes.index(r['五类']) for r in rows])
@torch.no_grad()
def main():
 if (O/'cloud.active').exists() or (O/'expanded_fusion.json').exists():
  raise SystemExit('Cloud run active or evaluation already complete. Local queue cancelled.')
 print('verified',sha, y[train].bincount().tolist())
 assert all((R/rows[i]['图片路径']).is_file() for i in new)
 cache=torch.load(D/'fusion.pt',weights_only=True)
 assert cache['sha']==pb.sha and cache['h']==252 and cache['x'].shape==(11292,1536)
 from transformers import Dinov2Model
 sys.path.insert(0, str(D.parent))
 from inputs import pin
 pin(D)
 model,info=Dinov2Model.from_pretrained(D,use_safetensors=True,local_files_only=True,output_loading_info=True)
 assert not any(info.values())
 model.requires_grad_(False).eval()
 print('waiting for idle')
 wait()
 torch.cuda.set_per_process_memory_fraction(.30)
 start=time.time()
 model.cuda()
 print(torch.cuda.get_device_name())
 def forward(batchrows):
  batch=torch.from_numpy(np.stack(list(pool.map(lambda r:image(r,252),batchrows)))).cuda()
  with torch.autocast('cuda',dtype=torch.float16):
   tokens=model(normalize(batch)).last_hidden_state
  assert tokens.shape[1:]==(649,768)
  return torch.cat([tokens[:,0].float(),tokens[:,1:].float().mean(1)],1).cpu()
 with ThreadPoolExecutor(3) as pool:
  check=forward(pb.rows[:16])
  print('cache difference',float((check-cache['x'][:16]).abs().max()))
  torch.testing.assert_close(check,cache['x'][:16],rtol=1e-4,atol=1e-4)
  for start_idx in range(0,len(new),2048):
   dest=O/f'block_{start_idx}.pt'
   if dest.exists():continue
   parts=[]
   chunk=new[start_idx:start_idx+2048]
   for j in range(0,len(chunk),16):
    if j%256==0:
     used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0'],text=True))
     if used-torch.cuda.memory_reserved()/2**20>3500:raise SystemExit('GPU busy, pausing')
    parts.append(forward([rows[i] for i in chunk[j:j+16]]))
   x=torch.cat(parts)
   assert torch.isfinite(x).all()
   tmp=dest.with_suffix('.tmp')
   torch.save(dict(x=x,sha=sha,idx=chunk,seconds=time.time()-start,gpu=torch.cuda.get_device_name()),tmp)
   tmp.replace(dest)
   print(start_idx+len(chunk),round(time.time()-start,1),'s')
if __name__=='__main__':main()
