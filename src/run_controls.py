"""Evaluate matched ProtoMatch and two independently refitted pooling settings."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn
from sklearn.metrics import roc_curve
import torch

import evaluate as release
from model import class_thresholds


PARTITIONS = (1337, 1338, 1339)
MODES = (('topq_refit', 0.625), ('mean_pool_refit', 1.0))


def csv_output(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def prototype_vectors(tiles, truth, training_combinations, names):
    """Use the upstream held-out driver’s pure-culture-first, present-class fallback."""
    table = []
    for i, species in enumerate(names):
        selected = training_combinations == species
        if not selected.any():
            selected = truth[:, i].astype(bool)
        if not selected.any():
            raise ValueError(f'No fitting examples for {species}')
        proto = tiles[selected].mean(axis=(0, 1), dtype=np.float64)
        length = np.linalg.norm(proto)
        if not np.isfinite(length) or length == 0:
            raise ValueError(f'Invalid prototype for {species}')
        table.append(proto / length)
    return np.asarray(table, dtype=np.float32)


def matched_protomatch(args, targets):
    for seed, (target, sha) in targets.items():
        fit_dir = args.fit / str(seed)
        manifest = json.loads((fit_dir / 'manifest.json').read_bytes())
        if manifest['manifest_sha256'] != sha:
            raise ValueError(f'Split digest mismatch in {seed}')
        train, val = (manifest['splits'][k] for k in ('train', 'val'))
        test = target['splits']['test']
        if {r['combo'] for r in train + val} & {r['combo'] for r in test}:
            raise ValueError(f'Fitting and test combinations overlap in {seed}')
        if manifest['class_names'] != target['class_names']:
            raise ValueError(f'Species order differs in {seed}')
        if (len(train),len(val),len(test)) != (744,186,27000):
            raise ValueError(f'Mismatched image budget in {seed}')
        tr, = release.read_cache(fit_dir/'train-random-tiles.npz',train,'tiles')
        va, = release.read_cache(fit_dir/'val-grid-tiles.npz',val,'pooled')
        te, = release.read_cache(args.cache/str(seed)/'test-grid-tiles.npz',test,'pooled')
        p = prototype_vectors(tr, release.labels(train), np.array([r['combo'] for r in train]),
                              target['class_names'])
        # The cached image vector is the mean of L2-normalized tile embeddings.
        # Averaging tile-wise cosine products therefore equals multiplying this mean
        # by the unit prototype. Renormalizing the pooled image would change the score.
        val_scores, test_scores = va @ p.T, te @ p.T
        y_val, y_test = release.labels(val), release.labels(test)
        threshold = class_thresholds(val_scores, y_val, .05)
        folder = args.output/'protomatch_matched'/str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'predictions.npz', paths=release.paths(test),
            val_scores=val_scores, val_labels=y_val, test_scores=test_scores, test_labels=y_test,
            thresholds=threshold, predicted=test_scores>threshold, prototypes=p)
        print(f'Matched ProtoMatch {seed}: 744 fitting, 186 validation, 27000 test',flush=True)


def sample_f1(y, p):
    totals = y.sum(axis=1) + p.sum(axis=1)
    if (totals==0).any():
        raise ValueError('Unexpected all-negative target and prediction')
    return 2*(y&p).sum(axis=1)/totals


def scores_summary(y, p, scores):
    count=(y&p).sum(axis=0)
    roc=[]
    for i in range(y.shape[1]):
        fpr,tpr,_=roc_curve(y[:,i],scores[:,i],drop_intermediate=False)
        levels, first=np.unique(tpr,return_index=True)
        roc.append(float(np.interp(.95,levels,fpr[first])))
    return dict(sample_f1=float(sample_f1(y,p).mean()),
        macro_f1=float((2*count/(y.sum(axis=0)+p.sum(axis=0))).mean()),
        positive_recall=float(count.sum()/y.sum()),
        negative_fpr=float((~y&p).sum()/(~y).sum()),
        exact_match=float((y==p).all(axis=1).mean()), macro_fpr95=float(np.mean(roc)))


def summarize(args, targets):
    comparison, intervals, pairs = [], [], []
    order = (*[name for name,_ in MODES], 'protomatch_matched')
    for seed, (target, _) in targets.items():
        test=target['splits']['test']
        expected=release.paths(test)
        combos=np.array([r['combo'] for r in test])
        truth=release.labels(test).astype(bool)
        metrics={}
        for mode in order:
            file=args.output/mode/str(seed)/'predictions.npz'
            with np.load(file,allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['paths'],expected)
                np.testing.assert_array_equal(saved['test_labels'],truth)
                cuts=class_thresholds(saved['val_scores'],saved['val_labels'],.05)
                np.testing.assert_allclose(cuts,saved['thresholds'],atol=1e-13,rtol=0)
                pred=saved['predicted'].astype(bool)
                np.testing.assert_array_equal(pred,saved['test_scores']>cuts)
                row=scores_summary(truth,pred,saved['test_scores'])
                comparison.append(dict(partition=seed,configuration=mode,images=len(test),**row))
                metrics[mode]=sample_f1(truth,pred)
        for contrast in ('mean_pool_refit','protomatch_matched'):
            delta=metrics['topq_refit']-metrics[contrast]
            observed=[]
            for group in np.unique(combos):
                mask=combos==group
                if mask.sum()!=3000:
                    raise ValueError(f'Unexpected group size in {seed} / {group}')
                v=float(delta[mask].mean())
                observed.append(v)
                pairs.append(dict(partition=seed,control=contrast,combination=group,images=3000,delta_f1=v))
            if len(observed)!=9:
                raise ValueError(f'Unexpected number of test combinations in {seed}')
            draws=np.random.default_rng(20261203+seed).choice(observed,size=(10000,9),replace=True).mean(1)
            low,high=np.quantile(draws,[.025,.975])
            intervals.append(dict(partition=seed,control=contrast,delta_f1=float(np.mean(observed)),
                                  ci_low=float(low),ci_high=float(high)))
    csv_output(args.output/'comparison.csv',comparison)
    csv_output(args.output/'paired_intervals.csv',intervals)
    csv_output(args.output/'combination_differences.csv',pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','repartitions','fit','cache','output'):
        p.add_argument(f'--{key}',required=True,type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    targets,_=release.manifest_set(args.source,args.repartitions)
    if tuple(sorted(targets))!=PARTITIONS:
        raise ValueError('Expected all three prereferenced partitions')
    torch.set_num_threads(2)
    matched_protomatch(args,targets)

    # Reuse the decoded read-only test cache so both refits see identical features.
    load_union=release.read_union
    @lru_cache(maxsize=1)
    def cached_union(cache, paths):
        return load_union(cache, paths)
    release.read_union=lambda cache, paths:cached_union(cache,tuple(paths))
    for mode,q in MODES:
        release.evaluate(release.parse_args([
            str(args.source),str(args.repartitions),str(args.fit),str(args.cache),
            str(args.output/mode),'--refit','--q',str(q),
        ]))
    summarize(args,targets)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    meta={
        'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'scipy':scipy.__version__,'scikit_learn':sklearn.__version__, 'partitions':list(PARTITIONS),
        'split_sha256':{str(seed):digest for seed,(_,digest) in targets.items()},
        'source_sha256':{name:sha(Path(__file__).with_name(name)) for name in ('run_controls.py','evaluate.py','model.py')},
        'fit_images':744,'validation_images':186,'test_images':27000,
        'encoder':'Frozen DINOv2 ViT-B/14 release features',
        'proto_readout':'Upstream held-out prototype initialization; mean tile-wise cosine product using cached pooled grid features. Fitted on the shared 744-image pool of stored random tiles.',
        'heads':'Both q values independently refitted using release loss, initialization seeds and training hyperparameters.',
        'thresholds':'Per class, validation positive 5th percentile; strict >.',
        'intervals':'10000 paired bootstrap resamples of 9 held-out combination means, conditional on fitted models and thresholds.',
        'analysis_scope':'Previously inspected partitions; exploratory matched comparisons.'}
    (args.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print('All matched controls completed.',flush=True)


if __name__=='__main__':
    main()
