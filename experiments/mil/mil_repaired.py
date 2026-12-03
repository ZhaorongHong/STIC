"""32-window, train-combination MIL pilot; official test is never read."""
import copy, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from model import TileReadout, topq_logits, hard_negative_loss, fuse, class_thresholds

from mil_attention_pilot import indices,metrics,NAMES

FIT=ROOT/'复跑/锁定版32窗口/拟合缓存'
GRID=ROOT/'实验'/'Omnipose Top-q_历史归档_20261201'/'复跑'/'拟合缓存'
OUT=ROOT/'output'/'PHOEBI_MIL修复版_32候选内部小试'
Q=.625; SEEDS=(1337,1338,1339); EPOCHS=15

class TopHead(nn.Module):
    def __init__(self):super().__init__();self.out=nn.Linear(768,6)
    def forward(self,x,m):
        z=self.out(x);return topq_logits(z,m,Q),z,None

class AttentionHead(nn.Module):
    def __init__(self):
        super().__init__();self.out=nn.Linear(768,6);self.att=nn.Linear(768,6)
        nn.init.zeros_(self.att.weight);nn.init.zeros_(self.att.bias)
    def forward(self,x,m):
        z=self.out(x);raw=self.att(x).masked_fill(~m[:,:,None],-1e4)
        w=raw.softmax(1)*m[:,:,None];w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
        return (w*z).sum(1),z,w
    def anchor_dist(self,x,m):
        raw=self.att(x);a=torch.sigmoid(raw)*m[:,:,None]
        return a/a.sum(1,keepdim=True).clamp_min(1e-8)

class DenseHead(nn.Module):
    def __init__(self):super().__init__();self.proj=nn.Linear(768,64);self.out=nn.Linear(64,6)
    def forward(self,x,m):
        z=self.out(F.relu(self.proj(x)));return topq_logits(z,m,Q),z,None

class SlotHead(nn.Module):
    """Soft slots and low-rank experts; MAMMOTH-inspired, not exact replication."""
    def __init__(self):
        super().__init__();self.proj=nn.Linear(768,64);self.slots=nn.Parameter(torch.randn(4,2,2,16)*.05)
        self.shared=nn.Parameter(torch.randn(4,16,8)*.05);self.expert=nn.Parameter(torch.randn(4,2,8,16)*.05)
        self.out=nn.Linear(64,6)
    def forward(self,x,m):
        h=self.proj(x).reshape(x.shape[0],x.shape[1],4,16)
        # Head-specific two experts with two softly pooled slots each.
        raw=torch.einsum('bnhd,hesd->bnhes',h,self.slots).masked_fill(~m[:,:,None,None,None],-1e4)
        w=raw.softmax(1)*m[:,:,None,None,None];w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
        slots=torch.einsum('bnhes,bnhd->bhesd',w,h)
        low=torch.einsum('bhesd,hdq->bhesq',slots,self.shared)
        z=torch.einsum('bhesq,heqd->bhesd',low,self.expert)
        z=F.layer_norm(F.relu(z),(16,)).permute(0,2,3,1,4).reshape(x.shape[0],4,64)
        logits=self.out(z);mask=m.any(1)[:,None].expand(-1,4)
        return topq_logits(logits,mask,Q),logits,w

class CrossHead(TopHead):
    def __init__(self):
        super().__init__();self.project=nn.Linear(768,64);self.prototypes=nn.Parameter(torch.randn(6,64)*.05)
    def representation(self,x,m):
        h=F.normalize(self.project(x),dim=-1);valid=m[:,:,None]
        h=h*valid;bag=F.normalize(h.sum(1)/valid.sum(1).clamp_min(1),dim=-1)
        assignment=(h@F.normalize(self.prototypes,dim=-1).T/.2).softmax(-1)*valid
        slots=torch.einsum('bnk,bnd->bkd',assignment,h)/assignment.sum(1)[:,:,None].clamp_min(1e-8)
        return bag,F.normalize(slots,dim=-1)

def augment_pure(x,m,y,ids,all_x,all_m,all_y,rng):
    """Keep all source candidates; append samples from a different pure bag."""
    extra=torch.zeros_like(x);extra_m=torch.zeros_like(m);eligible=0;added=0
    for j,idx in enumerate(ids.tolist()):
        if int(y[j].sum())!=1:continue
        pool=torch.where((all_y==y[j]).all(1)&all_m.any(1))[0];pool=pool[pool!=idx]
        if not len(pool):continue
        peer=pool[torch.randint(len(pool),(1,),generator=rng).item()]
        avail=torch.where(all_m[peer])[0]; n=min(len(avail),max(1,int(m[j].sum())//2))
        chosen=avail[torch.randperm(len(avail),generator=rng)[:n]]
        extra[j,:n]=all_x[peer,chosen];extra_m[j,:n]=True;eligible+=1;added+=n
    return torch.cat((x,extra),1),torch.cat((m,extra_m),1),eligible,added

def ema_update(teacher,student,decay=.99):
    with torch.no_grad():
        for t,s in zip(teacher.parameters(),student.parameters(),strict=True):t.mul_(decay).add_(s,alpha=1-decay)

def train(x,mask,y,mode,seed):
    torch.manual_seed(seed);order=torch.Generator().manual_seed(seed);aug=torch.Generator().manual_seed(seed+100000)
    x=torch.tensor(x.astype(np.float32))*np.sqrt(768);mask=torch.tensor(mask);y=torch.tensor(y)
    net={'topq':TopHead,'attention':AttentionHead,'dense':DenseHead,'slots':SlotHead,'crossbag':CrossHead}[mode]()
    teacher=copy.deepcopy(net).eval() if mode in ('attention','crossbag') else None
    if teacher:
        for p in teacher.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03);ids=torch.where(mask.any(1))[0];history=[]
    for epoch in range(EPOCHS):
        stats={'loss':0.,'batches':0,'aug_bags':0,'extra_instances':0}
        for ix in ids[torch.randperm(len(ids),generator=order)].split(32):
            xb=x[ix];mb=mask[ix];yb=y[ix];aux=torch.tensor(0.)
            p,z,w=net(xb,mb)
            if mode=='attention':
                with torch.no_grad():anchor=teacher.anchor_dist(xb,mb)
                kl=(anchor*(anchor.clamp_min(1e-8).log()-w.clamp_min(1e-8).log())).sum(1).mean()
                keep=(torch.rand(mb.shape,generator=aug)>.2)&mb
                empty=~keep.any(1);keep[empty]=mb[empty]
                dropped=net(xb,keep)[0]
                # Candidate dropout is our adaptation; not ASMIL FEAT-token dropout.
                aux=.1*kl+.2*F.binary_cross_entropy_with_logits(dropped,yb)
            elif mode=='crossbag':
                xa,ma,c,n=augment_pure(xb,mb,yb,ix,x,mask,y,aug)
                x2,m2,_,_=augment_pure(xb,mb,yb,ix,x,mask,y,aug)
                pa=net(xa,ma)[0];b,groups=net.representation(xa,ma)
                with torch.no_grad():bt,gt=teacher.representation(x2,m2)
                logits=b@bt.T/.2
                # Identity-consistency only; same-bag augmented views.
                contrast=F.cross_entropy(logits,torch.arange(len(ix)))
                group=(1-(groups*gt).sum(-1)).mean()
                aux=.5*F.binary_cross_entropy_with_logits(pa,yb)+.02*(contrast+group)
                stats['aug_bags']+=c;stats['extra_instances']+=n
            loss=F.binary_cross_entropy_with_logits(p,yb,reduction='none')
            weighted=(loss*(yb+(1-yb)*p.sigmoid().pow(4))).mean()
            # Slots are the downstream instances; original candidates apply
            # to the other heads. Training skips empty input bags.
            loss_mask=mb.any(1)[:,None].expand(-1,z.shape[1]) if mode=='slots' else mb
            objective=weighted+2*hard_negative_loss(z,loss_mask,yb,[0,1])+aux
            opt.zero_grad();objective.backward();opt.step()
            if teacher:ema_update(teacher,net)
            stats['loss']+=float(objective.detach());stats['batches']+=1
        stats['loss']/=stats['batches'];history.append(stats)
    return net.eval(),history

@torch.inference_mode()
def evaluate_heads(heads,x,m,prior):
    x=torch.tensor(x.astype(np.float32))*np.sqrt(768);mask=torch.tensor(m)
    probs=[];att=[]
    for h in heads:
        pooled,z,w=h(x,mask);probs.append(pooled.sigmoid())
        if isinstance(h,AttentionHead):att.append(w.numpy())
    p=torch.stack(probs).mean(0).numpy()
    return np.where(m.any(1)[:,None],p,prior),np.stack(att) if att else np.empty((0,))

def run():
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    for split in (1337,1338,1339):
        folder=FIT/str(split);m=json.loads((folder/'manifest.json').read_text(encoding='utf-8'));rows=m['splits']['train']
        paths=np.array([r['path'] for r in rows]);y=np.array([r['label'] for r in rows],np.float32);combos=np.array([r['combo'] for r in rows])
        with np.load(folder/'train-instances.npz') as d:
            np.testing.assert_array_equal(paths,d['paths']);x=d['instances'];valid=d['valid']
        if x.shape[1:]!=(32,768):raise ValueError('Expected actual 32-candidate features')
        with np.load(folder/'train-random-tiles.npz') as d:
            np.testing.assert_array_equal(paths,d['paths']);random_tiles=d['tiles'].mean(1,dtype=np.float32)
        with np.load(GRID/str(split)/'train-grid-tiles.npz') as d:
            mapping={v:i for i,v in enumerate(d['paths'])};grid=d['pooled'][[mapping[p] for p in paths]]
        (tr,cal,te),groups=indices(rows,split);prior=y[tr].mean(0)
        tile=TileReadout(random_tiles[tr],y[tr],combos[tr],NAMES);t=tile.score(grid)
        dest=OUT/str(split);dest.mkdir(exist_ok=True)
        report={'split':split,'candidate_cap':32,'q':Q,'epochs':EPOCHS,'groups':groups,'counts':{'train':int(tr.sum()),'calibration':int(cal.sum()),'internal_test':int(te.sum())},'methods':{}}
        for mode in ('topq','attention','dense','slots','crossbag'):
            heads=[];history=[]
            for seed in SEEDS:
                head,hist=train(x[tr],valid[tr],y[tr],mode,seed);heads.append(head);history.append(hist)
            cell,attention=evaluate_heads(heads,x,valid,prior);p=fuse(t,cell,valid);cut=class_thresholds(p[cal],y[cal]);pred=p[te]>cut
            report['methods'][mode]={'parameters_per_head':sum(v.numel() for v in heads[0].parameters()),'metrics':metrics(p[cal],y[cal],p[te],y[te],pred),'history':history}
            torch.save({'model':mode,'state_dicts':[h.state_dict() for h in heads],'q':Q,'seed':split},dest/f'{mode}.pt')
            np.savez_compressed(dest/f'{mode}.npz',paths=paths,train=tr,calibration=cal,internal_test=te,tile=t,cell=cell,fused=p,labels=y,thresholds=cut,attention=attention)
            (dest/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(split,mode,round(report['methods'][mode]['metrics']['sample_f1']*100,2),flush=True)

if __name__=='__main__':run()
