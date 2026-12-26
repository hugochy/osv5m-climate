from probe import P,R,torch,np,sys,time,sha,rows,train,val,test,classes,y,read,normalize,image,backbone,wait,json,csv,subprocess
@torch.no_grad()
def extract(h,out):
 from concurrent.futures import ThreadPoolExecutor
 model=backbone()
 print('CPU check',model(normalize(torch.from_numpy(image(rows[0],h))[None])).last_hidden_state.shape)
 if 'check' in sys.argv: return
 print('Waiting for idle GPU')
 wait()
 start=time.time()
 torch.cuda.set_per_process_memory_fraction(0.30)
 model.cuda()
 print(torch.cuda.get_device_name(),h)
 parts=[]
 with ThreadPoolExecutor(3) as pool:
  for i in range(0,len(rows),32):
   if i%512==0:
    used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0'],text=True))
    if used-torch.cuda.memory_reserved()/2**20>3500: raise SystemExit('GPU occupied, yielding')
   batch=torch.from_numpy(np.stack(list(pool.map(lambda r:image(r,h),rows[i:i+32])))).cuda()
   with torch.autocast('cuda',dtype=torch.float16):
    tokens=model(normalize(batch)).last_hidden_state
   assert tokens.shape[1:]==(649,384)
   feat=torch.cat([tokens[:,0].float(),tokens[:,1:].float().mean(1)],1).cpu()
   parts.append(feat)
   if i%1024==0:print(i,round(time.time()-start,1),'s')
 x=torch.cat(parts)
 assert x.shape==(11292,768) and torch.isfinite(x).all()
 ref=torch.load(P/'252'/'cls.pt',weights_only=True)
 assert ref['sha']==sha
 print('CLS max difference',float((x[:,:384]-ref['x']).abs().max()))
 torch.testing.assert_close(x[:,:384],ref['x'],rtol=1e-4,atol=1e-4)
 torch.save(dict(x=x,sha=sha,h=h,gpu=torch.cuda.get_device_name(),seconds=time.time()-start),out/'fusion.pt')
 print('features done',round(time.time()-start,1))
def evaluate(out):
 cache=torch.load(out/'fusion.pt',map_location='cpu',weights_only=True)
 assert cache['sha']==sha and cache['x'].shape==(11292,768)
 x=torch.nn.functional.normalize(cache['x'].float(),dim=1)
 assert torch.isfinite(x).all()
 counts=y[train].bincount()
 weight=counts.sum()/(5*counts)
 # Convex multinomial logistic regression. Tune L2 on validation only.
 best=-1
 scores=[]
 for reg in [0.01,0.003,0.001,0.0003,0.0001,0.00003,0.00001,0.000003]:
  head=torch.nn.Linear(768,5)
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
 h=252
 out=P/'fusion252';out.mkdir(exist_ok=True)
 if not (out/'fusion.pt').exists():extract(h,out)
 if 'check' not in sys.argv:evaluate(out)
