"""Locked 32-candidate MIL methods, training and full official LCO evaluation."""
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from model import TileReadout, fuse, class_thresholds
from evaluate import manifest_set,read_union,read_cache,labels,paths,sensitivities
from mil_cross_optimized import train
from mil_repaired import evaluate_heads,SEEDS,Q,EPOCHS

BASE=Path(__file__).resolve().parents[2]/'复跑'
sys.path.insert(0,str(BASE.parent/'code'))
DATA=BASE/'下载资料/03_PHOEBI_数据集/splits_lco.json'
PARTS=BASE/'实验/PHOEBI_小波KAN/cache/phoebi6-lco-repartitions'
FIT=BASE/'锁定版32窗口/拟合缓存'
CACHE=BASE/'锁定版32窗口/全量测试缓存'
OUT=Path(os.environ['MIL_LCO_OUTPUT'])
MODES=('topq','project_only','fixed_aug','multi_pos','multi_group')

def compute(heads,x,m,prior):
    out=[]
    for a in range(0,len(x),512):out.append(evaluate_heads(heads,x[a:a+512],m[a:a+512],prior)[0])
    return np.concatenate(out)

def class_metrics(y,p,decision,names,combo):
    truth=y.astype(bool); result={}
    for i,name in enumerate(names):
        result[name]={'auc':float(roc_auc_score(truth[:,i],p[:,i])),
                      'tp':int((truth[:,i]&decision[:,i]).sum()),
                      'fn':int((truth[:,i]&~decision[:,i]).sum()),
                      'fp':int((~truth[:,i]&decision[:,i]).sum()),
                      'tn':int((~truth[:,i]&~decision[:,i]).sum())}
    if 'bs' in names and 'bt' in names:
        bt=names.index('bt'); pure=combo=='bs'
        result['pure_bs_bt_false_positive']={'count':int((decision[:,bt]&pure).sum()),'total':int(pure.sum())}
    return result

def run():
    OUT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2)
    # Set methods and parameters once before accessing any official test predictions.
    provenance={'methods':MODES,'q':Q,'epochs':EPOCHS,'lr':.003,'hard_negative_multiplier':2,'candidate_cap':32,'seeds':SEEDS,'selection':'No tuning on official test', 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'locked_config.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    targets,union=manifest_set(DATA,PARTS);print('Loading union',len(union),flush=True)
    features,all_masks=read_union(CACHE,union);index={p:i for i,p in enumerate(union)}
    for partition,(target,digest) in targets.items():
        start=time.time();folder=FIT/str(partition);meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        if meta['manifest_sha256']!=digest or meta['class_names']!=target['class_names']:raise ValueError('manifest mismatch')
        tr=meta['splits']['train'];val=meta['splits']['val'];test=target['splits']['test'];names=meta['class_names']
        if {r['combo'] for r in tr+val}&{r['combo'] for r in test}:raise ValueError('LCO overlap')
        yt,yv,ytest=labels(tr),labels(val),labels(test)
        x,m=read_cache(folder/'train-instances.npz',tr,'instances','valid')
        xv,mv=read_cache(folder/'val-instances.npz',val,'instances','valid')
        tt,=read_cache(folder/'train-random-tiles.npz',tr,'tiles')
        tv,=read_cache(folder/'val-grid-tiles.npz',val,'pooled')
        tz,=read_cache(CACHE/str(partition)/'test-grid-tiles.npz',test,'pooled')
        count=meta['previous_train_rows'];tile=TileReadout(tt[:count].mean(1,dtype=np.float32),yt[:count],np.array([r['combo'] for r in tr[:count]]),names)
        tile_val=tile.score(tv);tile_test=tile.score(tz);prior=yt.mean(0)
        idx=np.array([index[p] for p in paths(test)]);mask=all_masks[idx];combos=np.array([r['combo'] for r in test])
        dest=OUT/str(partition);dest.mkdir(exist_ok=True)
        report={'split':partition,'manifest_sha256':digest,'counts':{'train':len(tr),'val':len(val),'test':len(test)},'methods':{}}
        for mode in MODES:
            heads=[];history=[]
            for seed in SEEDS:
                h,record=train(x,m,yt,mode,seed);heads.append(h);history.append(record)
            torch.save({'mode':mode,'partition':partition,'state_dicts':[h.state_dict() for h in heads]},dest/f'{mode}.pt')
            cval=compute(heads,xv,mv,prior);ctest=[]
            for a in range(0,len(idx),512):
                i=idx[a:a+512];ctest.append(compute(heads,features[i],all_masks[i],prior))
            ctest=np.concatenate(ctest)
            sv=fuse(tile_val,cval,mv);st=fuse(tile_test,ctest,mask);cut=class_thresholds(sv,yv);decision=st>cut
            score=sensitivities(sv,yv,st,ytest,decision)
            report['methods'][mode]={'parameters_per_head':sum(p.numel() for p in heads[0].parameters()),'metrics':score,'per_class':class_metrics(ytest,st,decision,names,combos),'history':history}
            np.savez_compressed(dest/f'{mode}_predictions.npz',paths=paths(test),combos=combos,test_labels=ytest,test_tile=tile_test,test_cell=ctest,test_scores=st,predicted=decision,val_scores=sv,val_labels=yv,thresholds=cut)
            (dest/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(partition,mode,round(score['sample_f1']*100,3),round(score['fpr95']*100,3),flush=True)
        print('completed',partition,'seconds',round(time.time()-start,1),flush=True)

if __name__=='__main__':run()
