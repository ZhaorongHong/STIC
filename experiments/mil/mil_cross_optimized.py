"""Predefined pure-culture fixed-budget cross-bag ablations."""
import copy,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mil_repaired import FIT,GRID,OUT,SEEDS,NAMES,Q,EPOCHS,CrossHead,TopHead,ema_update,evaluate_heads
from model import TileReadout,topq_logits,hard_negative_loss,fuse,class_thresholds
from mil_attention_pilot import indices,metrics
from torch import nn

DEST=OUT.parent/'PHOEBI_MIL跨包连接修复_内部小试'
MODES=('topq','project_only','fixed_aug','multi_pos','multi_group')

class ConnectedCrossHead(CrossHead):
    """Shared projection feeds classifier and contrastive branches."""
    def __init__(self):
        super().__init__();self.up=nn.Linear(64,768,bias=False);nn.init.zeros_(self.up.weight)
    def forward(self,x,m):
        z=self.out(x+.1*self.up(F.gelu(self.project(x))))
        return topq_logits(z,m,Q),z,None

def make_view(x,m,y,ids,allx,allm,ally,rng):
    """Replace at most 25% valid positions using a different pure same-class bag."""
    new=x.clone();events=[]
    for j,source in enumerate(ids.tolist()):
        if int(y[j].sum())!=1:continue
        choices=torch.where((ally==y[j]).all(1)&allm.any(1))[0];choices=choices[choices!=source]
        if not len(choices):continue
        peer=choices[torch.randint(len(choices),(1,),generator=rng).item()]
        own=torch.where(m[j])[0];other=torch.where(allm[peer])[0]
        n=min(len(other),int(len(own)*.25))
        if n==0:continue
        dst=own[torch.randperm(len(own),generator=rng)[:n]];src=other[torch.randperm(len(other),generator=rng)[:n]]
        new[j,dst]=allx[peer,src];events.append((source,int(peer),n))
    return new,events

def contrast_loss(a,b,y):
    logits=a@b.T/.2
    same=(y[:,None,:]==y[None,:,:]).all(-1)
    # Pure same-class bags are additional positives; matching mixed-label bags
    # are excluded as negatives but not asserted to share instance evidence.
    pure=(y.sum(1)==1);positive=torch.eye(len(y),dtype=torch.bool)|(same&pure[:,None]&pure[None,:])
    allowed=~same|positive
    numerator=torch.logsumexp(logits.masked_fill(~positive,-torch.inf),1)
    denominator=torch.logsumexp(logits.masked_fill(~allowed,-torch.inf),1)
    return (denominator-numerator).mean()

def train(x,mask,y,mode,seed):
    torch.manual_seed(seed);order=torch.Generator().manual_seed(seed);aug=torch.Generator().manual_seed(seed+100000);aug2=torch.Generator().manual_seed(seed+200000)
    x=torch.tensor(x.astype(np.float32))*np.sqrt(768);mask=torch.tensor(mask);y=torch.tensor(y)
    net=TopHead() if mode=='topq' else ConnectedCrossHead()
    teacher=copy.deepcopy(net).eval() if mode in ('multi_pos','multi_group') else None
    if teacher:
        for p in teacher.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03);ids=torch.where(mask.any(1))[0];history=[]
    for _ in range(EPOCHS):
        sums={'loss':0.,'batches':0,'aug_bags':0,'replaced_instances':0,'self_peers':0}
        for ix in ids[torch.randperm(len(ids),generator=order)].split(32):
            xb=x[ix];mb=mask[ix];yb=y[ix];p,z,_=net(xb,mb);aux=torch.tensor(0.)
            if mode not in ('topq','project_only'):
                xa,ev=make_view(xb,mb,yb,ix,x,mask,y,aug); pa=net(xa,mb)[0]
                eligible=torch.tensor([int(v.sum())==1 for v in yb],dtype=torch.bool)
                # Augmentation loss only on pure bags that can be paired.
                has=torch.tensor([int(v) in {e[0] for e in ev} for v in ix],dtype=torch.bool)
                if has.any():aux=aux+.5*F.binary_cross_entropy_with_logits(pa[has],yb[has])
                if teacher and has.any():
                    x2,ev2=make_view(xb,mb,yb,ix,x,mask,y,aug2)
                    b,slots=net.representation(xa,mb)
                    with torch.no_grad():bt,st=teacher.representation(x2,mb)
                    aux=aux+.02*contrast_loss(b,bt,yb)
                    if mode=='multi_group':aux=aux+.02*(1-(slots[has]*st[has]).sum(-1)).mean()
                sums['aug_bags']+=len(ev);sums['replaced_instances']+=sum(e[2] for e in ev);sums['self_peers']+=sum(e[0]==e[1] for e in ev)
            loss=F.binary_cross_entropy_with_logits(p,yb,reduction='none')
            weighted=(loss*(yb+(1-yb)*p.sigmoid().pow(4))).mean()
            objective=weighted+2*hard_negative_loss(z,mb,yb,[0,1])+aux
            opt.zero_grad();objective.backward();opt.step()
            if teacher:ema_update(teacher,net)
            sums['loss']+=float(objective.detach());sums['batches']+=1
        sums['loss']/=sums['batches'];history.append(sums)
    return net.eval(),history

def run():
    torch.set_num_threads(2);DEST.mkdir(parents=True,exist_ok=True)
    for split in (1337,1338,1339):
        folder=FIT/str(split);meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'));rows=meta['splits']['train']
        paths=np.array([r['path'] for r in rows]);y=np.array([r['label'] for r in rows],np.float32);combos=np.array([r['combo'] for r in rows])
        with np.load(folder/'train-instances.npz') as d:
            np.testing.assert_array_equal(paths,d['paths']);x=d['instances'];valid=d['valid']
        assert x.shape[1:]==(32,768)
        with np.load(folder/'train-random-tiles.npz') as d:
            np.testing.assert_array_equal(paths,d['paths']);random=d['tiles'].mean(1,dtype=np.float32)
        with np.load(GRID/str(split)/'train-grid-tiles.npz') as d:
            mapping={v:i for i,v in enumerate(d['paths'])};grid=d['pooled'][[mapping[p] for p in paths]]
        (tr,cal,te),groups=indices(rows,split);prior=y[tr].mean(0);tile=TileReadout(random[tr],y[tr],combos[tr],NAMES);t=tile.score(grid)
        dest=DEST/str(split);dest.mkdir(exist_ok=True);report={'split':split,'groups':groups,'methods':{}}
        for mode in MODES:
            hs=[];hist=[]
            for seed in SEEDS:
                h,trace=train(x[tr],valid[tr],y[tr],mode,seed);hs.append(h);hist.append(trace)
            cell,_=evaluate_heads(hs,x,valid,prior);p=fuse(t,cell,valid);cuts=class_thresholds(p[cal],y[cal]);pred=p[te]>cuts
            report['methods'][mode]={'metrics':metrics(p[cal],y[cal],p[te],y[te],pred),'history':hist}
            np.savez_compressed(dest/(mode+'.npz'),paths=paths,labels=y,train=tr,calibration=cal,internal_test=te,tile=t,cell=cell,scores=p,thresholds=cuts)
            torch.save({'mode':mode,'state_dicts':[h.state_dict() for h in hs]},dest/(mode+'.pt'))
            (dest/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(split,mode,round(report['methods'][mode]['metrics']['sample_f1']*100,3),flush=True)

if __name__=='__main__':run()
