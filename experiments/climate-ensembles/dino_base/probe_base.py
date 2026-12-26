from pathlib import Path
import sys,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'dino_small'))
from probe import P,R,torch,np,sys,time,sha,rows,train,val,test,classes,y,read,normalize,image,backbone,wait,json,csv,subprocess
@torch.no_grad()
def extract(h,out):
 from concurrent.futures import ThreadPoolExecutor
 from transformers import Dinov2Model
 sys.path.insert(0, str(D.parent))
 from inputs import pin
 pin(D)
 model,info=Dinov2Model.from_pretrained(D,use_safetensors=True,local_files_only=True,output_loading_info=True)
 assert not any(info.values()),info
 model.requires_grad_(False).eval()
 print('CPU check',model(normalize(torch.from_numpy(image(rows[0],h))[None])).last_hidden_state.shape)
 if 'check' in sys.argv: return
 print('Waiting for idle GPU')
 while True:
  if (D/'cloud.active').exists(): raise SystemExit('Cloud selected')
  wait()
  if not (D/'cloud.active').exists(): break
 start=time.time()
 torch.cuda.set_per_process_memory_fraction(0.30)
 model.cuda()
 print(torch.cuda.get_device_name(),h)
 parts=[]
 with ThreadPoolExecutor(3) as pool:
  for i in range(0,len(rows),16):
   if i%256==0:
    used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0'],text=True))
    if used-torch.cuda.memory_reserved()/2**20>3500: raise SystemExit('GPU occupied, yielding')
   batch=torch.from_numpy(np.stack(list(pool.map(lambda r:image(r,h),rows[i:i+16])))).cuda()
   with torch.autocast('cuda',dtype=torch.float16):
    tokens=model(normalize(batch)).last_hidden_state
   assert tokens.shape[1:]==(649,768)
   feat=torch.cat([tokens[:,0].float(),tokens[:,1:].float().mean(1)],1).cpu()
   parts.append(feat)
   if i%1024==0:print(i,round(time.time()-start,1),'s')
 x=torch.cat(parts)
 assert x.shape==(11292,1536) and torch.isfinite(x).all()
 torch.save(dict(x=x,sha=sha,h=h,gpu=torch.cuda.get_device_name(),seconds=time.time()-start),out/'fusion.pt')
 print('features done',round(time.time()-start,1))
def evaluate(out,width):
 cache=torch.load(D/'fusion.pt',map_location='cpu',weights_only=True)
 assert cache['sha']==sha and cache['x'].shape==(11292,1536)
 x=torch.nn.functional.normalize(cache['x'][:,:width].contiguous().float(),dim=1)
 assert torch.isfinite(x).all()
 counts=y[train].bincount()
 weight=counts.sum()/(5*counts)
 # Convex multinomial logistic regression. Tune L2 on validation only.
 best=-1
 scores=[]
 for reg in [0.01,0.003,0.001,0.0003,0.0001,0.00003,0.00001,0.000003]:
  head=torch.nn.Linear(width,5)
  torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
  opt=torch.optim.LBFGS(head.parameters(),max_iter=250,line_search_fn='strong_wolfe')
  X,Y=x[train],y[train]
  def closure():
   opt.zero_grad()
   loss=torch.nn.functional.cross_entropy(head(X),Y,weight=weight)+.5*reg*head.weight.square().sum()
   loss.backward()
   return loss
  opt.step(closure)
  s=int((head(x[val]).argmax(1)==y[val]).sum())
  print(reg,s,s/1557)
  scores.append((reg,s))
  if s>best: best=s;chosen=reg;winner=head
 torch.save(dict(head=winner.state_dict(),reg=chosen,classes=classes,normalize='L2',sha=sha,h=cache['h']),out/'head.pt')
 p=winner(x[test]).argmax(1)
 print('test',int((p==y[test]).sum()),len(p))
if __name__=='__main__':
 if not (D/'fusion.pt').exists():extract(252,D)
 if 'check' not in sys.argv:
  for name,width in [('cls',768),('fusion',1536)]:
   out=D/name
   out.mkdir(exist_ok=True)
   evaluate(out,width)
