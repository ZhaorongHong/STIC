"""Internal held-combination pilot using archived 16-cell features, never LCO test."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_curve, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from model import TileReadout, fit_cell_heads, cell_scores, fuse, class_thresholds, hard_negative_loss

FIT=ROOT/'实验'/'Omnipose Top-q_历史归档_20261201'/'复跑'/'拟合缓存'
OUT=ROOT/'output'/'PHOEBI_MIL注意力_训练内部小试'
NAMES=['bs','bt','fj','ka','mx','pf']

class AttentionMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.instance=nn.Linear(768,6)
        self.attention=nn.Linear(768,6)
        nn.init.zeros_(self.attention.weight); nn.init.zeros_(self.attention.bias)
    def forward(self,x,mask):
        z=self.instance(x)
        a=self.attention(x).masked_fill(~mask[:,:,None],-1e4)
        a=a.softmax(dim=1)*mask[:,:,None]
        a=a/a.sum(dim=1,keepdim=True).clamp_min(1e-8)
        return (a*z).sum(dim=1),z,a

def train_att(x,mask,y):
    x=torch.tensor(x.astype(np.float32))*np.sqrt(768)
    mask=torch.tensor(mask); y=torch.tensor(y)
    heads=[]
    for seed in (1337,1338,1339):
        torch.manual_seed(seed);g=torch.Generator().manual_seed(seed)
        net=AttentionMIL();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
        ids=torch.where(mask.any(1))[0]
        for epoch in range(30):
            for idx in ids[torch.randperm(len(ids),generator=g)].split(32):
                pooled,z,_=net(x[idx],mask[idx]); target=y[idx]
                loss=F.binary_cross_entropy_with_logits(pooled,target,reduction='none')
                weight=target+(1-target)*pooled.sigmoid().pow(4)
                loss=(loss*weight).mean()+hard_negative_loss(z,mask[idx],target,[0,1])
                opt.zero_grad();loss.backward();opt.step()
        heads.append(net.eval())
    return heads

@torch.inference_mode()
def score_att(nets,x,mask,prior):
    x=torch.tensor(x.astype(np.float32))*np.sqrt(768);m=torch.tensor(mask)
    scores=torch.stack([net(x,m)[0].sigmoid() for net in nets]).mean(0).numpy()
    return np.where(mask.any(1)[:,None],scores,prior)

def indices(rows,partition):
    groups=np.array([x['combo'] for x in rows]); y=np.array([x['label'] for x in rows],np.float32)
    unique=np.unique(groups); pure=set(NAMES)
    candidates=np.array([x for x in unique if x not in pure])
    rng=np.random.default_rng(20261202+partition)
    for _ in range(10000):
        shuffled=rng.permutation(candidates);test=shuffled[:6];val=shuffled[6:11]
        train=np.array([x for x in unique if x not in set(test)|set(val)])
        masks=[np.isin(groups,g) for g in (train,val,test)]
        if all(np.all(y[m].sum(0)>0) and np.all((1-y[m]).sum(0)>0) for m in masks):return masks,{'train':train.tolist(),'calibration':val.tolist(),'test':test.tolist()}
    raise ValueError('Could not form class-covered combination partitions')

def metrics(val,yv,p,y,decision):
    truth=y.astype(bool);tp=(truth&decision).sum(0);fn=(truth&~decision).sum(0);fp=(~truth&decision).sum(0)
    denom=truth.sum(1)+decision.sum(1)
    f1=np.divide(2*(truth&decision).sum(1),denom,out=np.zeros(len(y)),where=denom!=0).mean()
    ranks=np.stack([np.searchsorted(np.sort(val[yv[:,i]==1,i]),p[:,i],side='left')/sum(yv[:,i]==1) for i in range(6)],1)
    fpr,tpr,_=roc_curve(truth.ravel(),ranks.ravel(),drop_intermediate=False)
    levels,idx=np.unique(tpr,return_index=True)
    return dict(sample_f1=float(f1),fpr95=float(np.interp(.95,levels,fpr[idx])),recall=float(tp.sum()/truth.sum()),fpr=float(fp.sum()/(~truth).sum()),per_class={NAMES[i]:{'auroc':float(roc_auc_score(y[:,i],p[:,i])),'tp':int(tp[i]),'fn':int(fn[i]),'fp':int(fp[i])} for i in range(6)})

def main():
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for split in (1337,1338,1339):
        folder=FIT/str(split);m=json.loads((folder/'manifest.json').read_text(encoding='utf-8'));rows=m['splits']['train']
        y=np.array([r['label'] for r in rows],np.float32);groups=np.array([r['combo'] for r in rows]);paths=np.array([r['path'] for r in rows])
        with np.load(folder/'train-instances.npz') as d:
            np.testing.assert_array_equal(paths,d['paths']);x=d['instances'];mask=d['valid']
        with np.load(folder/'train-grid-tiles.npz') as d:
            np.testing.assert_array_equal(paths,d['paths']);tiles=d['pooled']
        parts,combos=indices(rows,split);tr,cal,te=parts
        prior=y[tr].mean(0);tile=TileReadout(tiles[tr],y[tr],groups[tr],NAMES)
        ts=tile.score(tiles); top=fit_cell_heads(x[tr],mask[tr],y[tr],NAMES);att=train_att(x[tr],mask[tr],y[tr])
        s_top=cell_scores(top,x,mask,prior);s_att=score_att(att,x,mask,prior)
        # Heuristic gate: a branch disagreement triggers conservative Tile weight.
        w=np.where((mask.sum(1)[:,None]<=4)|(np.abs(ts-s_att)>.35),.90,.65)
        predictions={'tile':ts,'topq_fused':fuse(ts,s_top,mask),'attention_fused':fuse(ts,s_att,mask),'attention_disagreement_gate':np.where(mask.any(1)[:,None],w*ts+(1-w)*s_att,ts)}
        r={'split':split,'counts':{'train':int(tr.sum()),'calibration':int(cal.sum()),'internal_test':int(te.sum())},'combos':combos,'metrics':{}}
        for name,p in predictions.items():
            cuts=class_thresholds(p[cal],y[cal]); decision=p[te]>cuts
            r['metrics'][name]=metrics(p[cal],y[cal],p[te],y[te],decision)
        results.append(r);print(split,{k:round(v['sample_f1']*100,2) for k,v in r['metrics'].items()},flush=True)
        (OUT/f'{split}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
