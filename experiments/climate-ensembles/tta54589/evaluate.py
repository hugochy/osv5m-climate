from extract import O,E,x,t,np,ids,load,csv,json
from run_ensemble import compute_metrics,fit_temperature,tune_alpha,paired_stats
from extract import C
t.set_num_threads(1)
parts=[load(O/f'batch{i}.pt') for i in range(0,len(ids),256)]
assert sum([p['ids'] for p in parts],[])==ids
z=t.cat([p['z'] for p in parts],2)
base=t.stack([t.cat([x[k+'_'+split+'_logits'] for split in ['val','test']]) for k in ['conv','dino']])
z=t.cat([base[None],z])
assert z.shape==(4,2,2457,5)
m=json.loads((E/'metrics.json').read_text('utf8'))
tc,td=[m['temperatures'][k] for k in ['T_conv','T_dino']]
v=x['y_val']
n=len(v)
classes=x['classes']
scores={}
settings={}
for name,idx in [('原图',[0]),('水平翻转',[0,1]),('双尺度',[0,2]),('双尺度加翻转',[0,1,2,3])]:
    c,d=z[idx].mean(0)
    for tune in ([False,True] if len(idx)>1 else [False]):
        k=name+('（重校准）' if tune else '')
        if tune:
            a,b=fit_temperature(c[:n],v),fit_temperature(d[:n],v)
            w=tune_alpha(c[:n]/a,d[:n]/b,v,False)[0]
        else:a,b,w=tc,td,.45
        s=w*(c/a)+(1-w)*(d/b)
        scores[k]=s[n:].argmax(1).numpy()
        val=compute_metrics(v.numpy(),s[:n].argmax(1).numpy(),classes)
        settings[k]=dict(views=idx,T=[a,b],conv=w,val=val,nll=t.nn.functional.cross_entropy(s[:n],v).item())
def rank(k):
    r=settings[k]
    return (r['val']['correct'],r['val']['macro_f1'],-r['nll'])
primary=max([k for k in settings if k!='原图' and '重校准' not in k],key=rank)
secondary=max([k for k in settings if '重校准' in k],key=rank)
(O/'selection.json').write_text(json.dumps(dict(primary=primary,secondary=secondary,settings=settings),ensure_ascii=False,indent=2),'utf8')
y=x['y_test'].numpy()
rows={r['id']:r['sequence'] for r in csv.DictReader((C/'manifest.csv').open(encoding='utf-8-sig')) if r['用途']=='test_T'}
seq=np.unique([rows[i] for i in ids[n:]],return_inverse=True)[1]
ref=scores['原图']
assert (ref==y).sum()==735
old={r['id']:r['验证集主选融合'] for r in csv.DictReader((E/'predictions.csv').open(encoding='utf-8-sig'))}
assert all(old[i]==classes[j] for i,j in zip(ids[n:],ref))
lines=['# 双模型 TTA 实验','',f'固定温度和权重的验证集首选为{primary}，重新校准组首选为{secondary}。两组各按验证准确率、Macro-F1、较低交叉熵排序。','',
'沿用 54,589 张训练图对应的 ConvNeXt-Tiny 与 DINOv2-Base CLS + Patch 模型。所有方案包含原图。各模型先对视图 Logits 取等权平均，再校准并加权融合。ConvNeXt 使用 128×256 和 160×320，DINOv2 使用 252×504 和 308×616。固定组沿用温度 2.2297 和 1.1112，重校准组在 1,557 张验证图上分别拟合温度并按 0.01 步长选择权重。测试集沿用原始 900 张。','',
'|方案|Conv 权重|验证准确率|测试正确数|测试准确率|Macro-F1|纠正 / 新错|配对 p 值|','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,p in scores.items():
    r=settings[k]
    q=r['test']=compute_metrics(y,p,classes)
    h=r['paired']=paired_stats(y,ref,p,seq)
    lines.append(f"|{k}|{r['conv']:.0%}|{r['val']['accuracy']:.2%}|{q['correct']}|{q['accuracy']:.2%}|{q['macro_f1']:.4f}|{h['wrong_to_right']} / {h['right_to_wrong']}|{h['mcnemar_p']:.3f}|")
lines+=['','超过 82% 需要至少答对 739 张。多次使用同一测试集，对照结果用于探索。配对检验未作多重比较调整。','',
'用项目虚拟环境依次运行 extract.py 和 evaluate.py。前者按批缓存新增视图，后者生成结果、逐图预测及验证集选择记录。']
print(*lines,sep='\n')
(O/'report.md').write_text('\n'.join(lines),'utf8')
(O/'results.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),'utf8')
with (O/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['id','真实类别',*scores])
    for i,key in enumerate(ids[n:]):w.writerow([key,classes[y[i]],*[classes[p[i]] for p in scores.values()]])
