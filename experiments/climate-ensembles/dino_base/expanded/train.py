from extract import O,D,R,pb,torch,rows,old,new,ids,read,classes,train,val,test,y,sha,side,sys,json,time
import csv
torch.set_num_threads(3)
clean=train & torch.tensor([k in old for k in ids])
assert clean.sum()==8717
assert int(clean.sum())==8717
features=torch.zeros(len(rows),1536)
ix=[i for i,k in enumerate(ids) if k in old]
features[ix]=torch.load(D/'fusion.pt',weights_only=True)['x'][[old[ids[i]] for i in ix]]
if 'clean' not in sys.argv:
 for start in range(0,len(new),2048):
  block=torch.load(O/f'block_{start}.pt',weights_only=True)
  assert block['sha']==sha and block['idx']==new[start:start+2048]
  features[block['idx']]=block['x']
 assert torch.isfinite(features).all() and (features.norm(dim=1)>0).all()
def fit(width,train):
 x=torch.nn.functional.normalize(features[:,:width].contiguous().float(),dim=1)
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
  print(width,reg,s,round(s/1557,5))
  scores.append((reg,s))
  if s>best: best=s;chosen=reg;winner=head

 name=('clean' if int(train.sum())==8717 else 'expanded')+('_cls' if width==768 else '_fusion')
 torch.save(dict(head=winner.state_dict(),reg=chosen,classes=classes,normalize='L2',sha=sha,h=252,train_count=int(train.sum()),width=width),O/(name+'.pt'))
 preds=winner(x[test]).argmax(1).tolist()
 result=dict(val=best/1557,validation_counts=scores,reg=chosen,counts=counts.tolist(),sha=sha,pred={k:classes[p] for k,p in zip([ids[i] for i in test.nonzero().flatten().tolist()],preds)})
 (O/(name+'.json')).write_text(json.dumps(result,indent=1),encoding='utf8')
 print(name,chosen,best,round(best/1557,5))
for width in [768,1536]:fit(width,clean if 'clean' in sys.argv else train)
