import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
scores=[]
for seed in (1337,1338,1339):
    folder=root/'results/locked32'/str(seed)
    with np.load(folder/'predictions.npz',allow_pickle=False) as a:
        y=a['test_labels'].astype(bool);p=a['predicted'].astype(bool)
        np.testing.assert_array_equal(p,a['test_scores']>a['thresholds'])
        denominator=y.sum(1)+p.sum(1)
        f1=np.divide(2*(y&p).sum(1),denominator,out=np.zeros(len(y),dtype=float),where=denominator!=0).mean()
        expected=json.loads((folder/'metrics.json').read_text())['sample_f1']
        np.testing.assert_allclose(f1,expected,rtol=0,atol=1e-12)
        scores.append(f1); print(seed,'images',len(y),'sample F1',f'{f1:.9%}')
print('Mean',f'{np.mean(scores):.9%}')
