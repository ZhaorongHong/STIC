import csv,json,pathlib
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[2]/'results/mil_connected_20261202'
SPLITS=(1337,1338,1339); MODES=('topq','project_only','fixed_aug','multi_pos','multi_group')
reports=[json.loads((ROOT/str(s)/'metrics.json').read_text(encoding='utf-8')) for s in SPLITS]
columns=('sample_f1','fpr95','positive_recall','negative_fpr')
rows=[];paired={}
for r in reports:
    for mode in MODES:
        x=r['methods'][mode];row={'split':r['split'],'method':mode,'images':r['counts']['test'],'parameters_per_head':x['parameters_per_head']}
        row.update({k:100*x['metrics'][k] for k in columns});rows.append(row)
for mode in MODES:
    selected=[x for x in rows if x['method']==mode];row={'split':'mean','method':mode,'images':'','parameters_per_head':selected[0]['parameters_per_head']}
    row.update({k:float(np.mean([x[k] for x in selected])) for k in columns});rows.append(row)
with (ROOT/'结果汇总.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for seed in SPLITS:
    fold=ROOT/str(seed)
    with np.load(fold/'topq_predictions.npz') as d:
        paths=d['paths'];y=d['test_labels'].astype(bool);combo=d['combos'];base=d['predicted'];base_score=d['test_scores']
    assert len(y)==27000 and len(np.unique(paths))==27000 and len(np.unique(combo))==9
    def samplef(p):return 2*(p&y).sum(1)/np.maximum(p.sum(1)+y.sum(1),1)
    base_f=samplef(base);groups=np.unique(combo);rng=np.random.default_rng(20261202);draw=rng.integers(len(groups),size=(5000,len(groups)))
    paired[str(seed)]={}
    for mode in MODES[1:]:
        with np.load(fold/(mode+'_predictions.npz')) as d:
            np.testing.assert_array_equal(paths,d['paths']);np.testing.assert_array_equal(y,d['test_labels']);pred=d['predicted']
        diff=samplef(pred)-base_f;group_diff=np.array([diff[combo==g].mean() for g in groups]);boot=group_diff[draw].mean(1)
        paired[str(seed)][mode]={'f1_delta_pp':float(diff.mean()*100),'95ci_group_bootstrap_pp':[float(x*100) for x in np.quantile(boot,[.025,.975])]}
(ROOT/'F1按组合配对区间.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2),encoding='utf-8')
for row in rows:print(row['split'],row['method'],*[f"{row[k]:.3f}" for k in columns])
print(json.dumps(paired,ensure_ascii=False))
