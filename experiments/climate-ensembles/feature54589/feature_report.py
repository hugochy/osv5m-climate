from train import *
@t.no_grad()
def report(views):
    h=load(F/'heads.pt')
    assert h['sha']==x['sha'] and h['classes']==classes
    refrows=read(O/'predictions.csv')
    assert [r['id'] for r in refrows]==ids[N:]
    truth=x['y_test']
    assert all(classes[y]==r['真实类别'] for y,r in zip(truth,refrows))
    old=lambda k:t.tensor([classes.index(r[k]) for r in refrows])
    ref=old('双尺度加翻转')
    assert int((ref==truth).sum())==741
    seq=np.unique([rows[i]['sequence'] for i in ev[N:]],return_inverse=True)[1]
    base=json.loads((O/'results.json').read_text('utf8'))
    results={}
    preds={}
    pick=h['best']+'_tta'
    def add(name,pred,m):
        val=m['accuracy']
        q=compute_metrics(truth.numpy(),pred.numpy(),classes)
        s=paired_stats(truth.numpy(),ref.numpy(),pred.numpy(),seq)
        results[name]=dict(val=m,test=q,paired=s)
        preds[name]=pred
        print(name,round(val,5),q['correct'],round(q['macro_f1'],5),s['wrong_to_right'],s['right_to_wrong'],flush=True)
    add('原 Logits 融合',old('原图'),base['原图']['val'])
    add('原 Logits 融合 + TTA',ref,base['双尺度加翻转']['val'])
    for kind,(rank,cfg,state) in h['winners'].items():
        head=net(kind,cfg['scale'])
        head.load_state_dict(state)
        z=head.eval()(views)
        for suffix,s in [('_orig',z[0]),('_tta',z.mean(0))]:
            m=metric(s[:N],x['y_val'])
            if suffix=='_tta':assert m['correct']==rank[0]
            add(kind+suffix,s[N:].argmax(1),m)
    lines=['# ConvNeXt-Tiny 与 DINOv2-Base 特征融合','',
    '按 1,557 张验证图的四视图准确率选择分类器，平分时比较 Macro-F1 和交叉熵。主选为 '+pick+'。测试集沿用 900 张原图，严格超过 83% 需要至少 748 张正确。','',
    '|方案|验证准确率|测试正确数|测试准确率|Macro-F1|相对 741 张纠正 / 新错|','|---|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        q=r['test']
        s=r['paired']
        lines.append(f"|{name}|{r['val']['accuracy']:.2%}|{q['correct']}|{q['accuracy']:.2%}|{q['macro_f1']:.4f}|{s['wrong_to_right']} / {s['right_to_wrong']}|")
    lines+=['','## 训练与评估','',
    '使用 expanded54589 清单的全部 54,589 张训练图。固定已微调的 ConvNeXt-Tiny 和预训练 DINOv2-Base，分别对 768 维分类前特征、1,536 维 CLS 与平均 Patch 拼接特征做 L2 归一化，再拼接为 2,304 维。用类别频数倒数加权交叉熵训练线性和 256 隐单元 GELU 分类头。线性头通过调整两组系数的 L2 惩罚控制相对尺度。MLP 含两层 Dropout。','',
    'orig 表示单视图对照，tta 对原图、水平翻转、放大、放大后翻转的分类头分数取平均。ConvNeXt 分辨率为 128×256 与 160×320，DINOv2 为 252×504 与 308×616。两组特征融合对照各自沿用同一分类头。原 Logits 对照直接取自上次 TTA 逐图预测。验证集曾用于骨干选型，测试集已用于多次比较，结果用于探索。','']
    for kind,(_,cfg,_) in h['winners'].items():lines.append(f'- {kind} 参数为 {cfg}')
    lines+=['','项目虚拟环境依次运行 features.py 和 train.py 即可复现。feature_report.py 可单独重评已有 heads.pt。results.json 含混淆矩阵、序列重采样区间和配对检验。']
    (F/'report.md').write_text('\n'.join(lines),'utf8')
    (F/'results.json').write_text(json.dumps(dict(selected=pick,results=results),indent=2,ensure_ascii=False),'utf8')
    with (F/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','真实类别',*preds])
        for i,key in enumerate(ids[N:]):w.writerow([key,classes[truth[i]],*[classes[p[i]] for p in preds.values()]])
if __name__=='__main__':report(inputs()[1])
