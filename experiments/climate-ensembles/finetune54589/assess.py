from tune import *
from run_ensemble import compute_metrics,fit_temperature,tune_alpha,paired_stats
n=1557
v=x['y_val']
@t.inference_mode()
def infer():
    assert load(W/'resume.pt')['next']==853
    model=Tune().eval()
    guard(True)
    t.cuda.set_per_process_memory_fraction(.32)
    model.cuda()
    final=load(W/'final.pt')
    assert final['sha']==x['sha'] and final['images']==54589
    model.restore(final['model'])
    tic=time.time()
    digest=hashlib.sha256((W/'final.pt').read_bytes()).hexdigest()
    logits=[]
    for i in range(0,len(ev),256):
        name=W/f'tta_{i}.pt'
        if not name.exists():
            pieces=[]
            for j,(small,big) in enumerate(batches(ev[i:i+256],12,[252,308])):
                if j%6==0:guard()
                a,b=norm(small),norm(big)
                pieces.append(t.stack([model(u).cpu() for u in [a,a.flip(3),b,b.flip(3)]]))
            z=t.cat(pieces,1)
            assert t.isfinite(z).all()
            save(dict(ids=ids[i:i+256],digest=digest,z=z),name)
            log('TTA',i+z.size(1),round(time.time()-tic,1))
        part=load(name)
        assert part['ids']==ids[i:i+256] and part['digest']==digest
        logits.append(part['z'])
    save(dict(ids=ids,digest=digest,z=t.cat(logits,1)),W/'scores.pt')
def report():
    tuned=load(W/'scores.pt')
    assert tuned['ids']==ids and tuned['digest']==hashlib.sha256((W/'final.pt').read_bytes()).hexdigest()
    d=tuned['z']
    chunks=[load(O/f'batch{i}.pt') for i in range(0,len(ids),256)]
    assert sum([r['ids'] for r in chunks],[])==ids
    base=t.stack([t.cat([x[k+'_'+s+'_logits'] for s in ['val','test']]) for k in ('conv','dino')])
    c,old=t.cat([base[None],t.cat([r['z'] for r in chunks],2)]).unbind(1)
    assert d.shape==c.shape==(4,2457,5)
    def fit(a,b):
        tc=fit_temperature(a[:n],v)
        td=fit_temperature(b[:n],v)
        w=tune_alpha(a[:n]/tc,b[:n]/td,v,False)[0]
        return [tc,td,w]
    def blend(a,b,params):
        tc,td,w=params
        return w*(a/tc)+(1-w)*(b/td)
    temp=json.loads((E/'metrics.json').read_text('utf8'))['temperatures']
    frozen=[temp['T_conv'],temp['T_dino'],.45]
    A,B=c.mean(0),d.mean(0)
    params=fit(c[0],d[0])
    alt=fit(A,B)
    conf=dict(frozen=frozen,primary=params,tta_calibration=alt,classes=x['classes'],manifest=x['sha'],digest=tuned['digest'])
    (W/'calibration.json').write_text(json.dumps(conf,indent=2),'utf8')
    logits={'冻结 DINO 原图':old[0],'微调 DINO 原图':d[0],'冻结 DINO 四视图':old.mean(0),'微调 DINO 四视图':B,
            '冻结融合原图':blend(c[0],old[0],frozen),'微调融合原图':blend(c[0],d[0],params),
            '冻结融合四视图':blend(A,old.mean(0),frozen),'微调融合四视图':blend(A,B,params),
            '微调融合四视图（四视图校准）':blend(A,B,alt)}
    ref=logits['冻结融合四视图'][n:].argmax(1).numpy()
    y=x['y_test'].numpy()
    seq=np.unique([rows[i]['sequence'] for i in ev[n:]],return_inverse=True)[1]
    prev=read(O/'predictions.csv')
    assert [r['id'] for r in prev]==ids[n:] and int((ref==y).sum())==741
    assert all(x['classes'][j]==r['双尺度加翻转'] for j,r in zip(ref,prev))
    results={}
    lines=['# DINOv2-Base 部分解冻与 ConvNeXt-Tiny 融合','',
    '使用 54,589 张训练图，1,557 张验证图和 900 张原始测试图。主结果使用完整一轮的 final.pt。对照组逐图核对上次四视图融合的 741 张正确预测。超过 83% 需要至少答对 748 张。','',
    '|方案|验证准确率|测试正确数|测试准确率|Macro-F1|相对 741 张纠正 / 新错|','|---|---:|---:|---:|---:|---:|']
    for k,s in logits.items():
        p=s.argmax(1).numpy()
        val=compute_metrics(v.numpy(),p[:n],x['classes'])
        q=compute_metrics(y,p[n:],x['classes'])
        stat=paired_stats(y,ref,p[n:],seq)
        results[k]=dict(val=val,test=q,paired=stat)
        lines.append(f"|{k}|{val['accuracy']:.2%}|{q['correct']}|{q['accuracy']:.2%}|{q['macro_f1']:.4f}|{stat['wrong_to_right']} / {stat['right_to_wrong']}|")
    lines+=['','## 配置','',
    '加载 DINOv2-Base 原始预训练权重和已有 1,536 维 CLS + 平均 Patch 分类头，对拼接特征做 L2 归一化。更新最后两块 Transformer、最终 LayerNorm 与分类头。训练输入 252×504，随机水平翻转。AdamW，主干与分类头峰值学习率分别为 1e-5 与 0.002，50 步预热和余弦衰减。按类别频数倒数的平方根加权交叉熵。微批 16，累积至 64。固定 ConvNeXt-Tiny。','',
    '四视图分别为原图、翻转、放大、放大翻转，DINOv2 高度 252 和 308，ConvNeXt 高度 128 和 160，宽度均为高度两倍。先在模型内平均 Logits，再按验证集温度和权重融合。主方案用原图验证分数拟合，对照另用四视图验证分数拟合。温度按交叉熵优化，ConvNeXt 权重按 0.01 搜索。','',
    f'主方案的 ConvNeXt 与 DINO 温度分别为 {params[0]:.5f} 和 {params[1]:.5f}，ConvNeXt 权重 {params[2]:.0%}。四视图重校准对照分别为 {alt[0]:.5f}、{alt[1]:.5f} 和 {alt[2]:.0%}。','',
    '原测试集已用于多轮对比，结果用于探索。训练执行 tune.py，之后执行 assess.py。重评使用 assess.py --report。final.pt 保存全部更新参数，其余参数沿用本地预训练模型。']
    (W/'report.md').write_text('\n'.join(lines),'utf8')
    (W/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),'utf8')
    with (W/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','真实类别',*logits])
        ps=t.stack(list(logits.values())).argmax(-1)
        for i,k in enumerate(ids[n:]):w.writerow([k,x['classes'][y[i]],*[x['classes'][u] for u in ps[:,i+n]]])
    print(*lines[:15],sep='\n')
    print(conf,results['微调融合四视图']['paired'])
if __name__=='__main__':
    if '--report' not in sys.argv:infer()
    report()
