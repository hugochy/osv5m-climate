from pathlib import Path
import csv,hashlib,sys,time,subprocess,os,json
P=Path(__file__).resolve().parent
R=P.parent/'osv5m-climate'

os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']=str(P/'hf')
import torch,numpy as np
from PIL import Image
torch.set_num_threads(2)
torch.manual_seed(0)
manifest=R/'data/original/osv5m_data/comparison.csv'
sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
assert sha=='ade37e32404368a66f5cd0e2cb9d7f0a5618ff3bea0a341c10d84a1306177f5c'
def read(p):
 with open(p,encoding='utf-8-sig') as f: return list(csv.DictReader(f))
rows=read(manifest)
sys.path.insert(0,str(P.parent))
from inputs import CLASSES as classes, verify_split
verify_split(rows,[2159,2119,2112,2099,346])
y=torch.tensor([classes.index(r['五类']) for r in rows])
train,val,test=[torch.tensor([r['用途']==k for r in rows]) for k in ('train','val','test_T')]
assert [int(m.sum()) for m in (train,val,test)]==[8835,1557,900]
assert len({r['id'] for r in rows})==11292
assert all((R/r['图片路径']).is_file() for r in rows)
def image(row,h):
 with Image.open(R/row['图片路径']) as im:
  return np.array(im.convert('RGB').resize((2*h,h),Image.Resampling.BILINEAR))
def normalize(x):
 x=x.permute(0,3,1,2).float()/255
 return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def backbone():
 from transformers import Dinov2Model
 sys.path.insert(0, str(P.parent))
 from inputs import pin
 pin(P)
 model,info=Dinov2Model.from_pretrained(P,use_safetensors=True,local_files_only=True,output_loading_info=True)
 print(info)
 assert not any(info.values())
 return model.requires_grad_(False).eval()
def idle():
 used,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits','-i','0'],text=True).strip().split(','))
 return used<3400 and util<35
def wait():
 count=0
 while count<3:
  count=count+1 if idle() else 0
  if count<3: time.sleep(10)
@torch.no_grad()
def extract(h,out):
 from concurrent.futures import ThreadPoolExecutor
 model=backbone()
 print('CPU check',model(normalize(torch.from_numpy(image(rows[0],h))[None])).last_hidden_state.shape)
 if 'check' in sys.argv: return
 print('Waiting for idle GPU')
 wait()
 start=time.time()
 model.cuda()
 print(torch.cuda.get_device_name(),h)
 parts=[]
 with ThreadPoolExecutor(3) as pool:
  for i in range(0,len(rows),32):
   batch=torch.from_numpy(np.stack(list(pool.map(lambda r:image(r,h),rows[i:i+32])))).cuda()
   with torch.autocast('cuda',dtype=torch.float16):
    feat=model(normalize(batch)).last_hidden_state[:,0].float().cpu()
   parts.append(feat)
   if i%1024==0:print(i,round(time.time()-start,1),'s')
 x=torch.cat(parts)
 assert x.shape==(11292,384) and torch.isfinite(x).all()
 torch.save(dict(x=x,sha=sha,h=h,gpu=torch.cuda.get_device_name(),seconds=time.time()-start),out/'cls.pt')
 print('features done',round(time.time()-start,1))
def evaluate(out):
 cache=torch.load(out/'cls.pt',map_location='cpu',weights_only=True)
 assert cache['sha']==sha and cache['x'].shape==(11292,384)
 x=torch.nn.functional.normalize(cache['x'].float(),dim=1)
 assert torch.isfinite(x).all()
 counts=y[train].bincount()
 weight=counts.sum()/(5*counts)
 # Convex multinomial logistic regression. Tune L2 on validation only.
 best=-1
 scores=[]
 for reg in [0.01,0.003,0.001,0.0003,0.0001,0.00003,0.00001,0.000003]:
  head=torch.nn.Linear(384,5)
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
 h=int(sys.argv[1])
 out=P/str(h);out.mkdir(exist_ok=True)
 if not (out/'cls.pt').exists():extract(h,out)
 if 'check' not in sys.argv:evaluate(out)
