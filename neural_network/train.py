#!/usr/bin/env python3
"""Train a one-hidden-layer neural classifier on saved protein embeddings.

Requires NumPy. Every held-out prediction is made by a model trained without
that protein's saved MMseqs2 cluster; no hyperparameters are selected on test folds.
"""
import csv, json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'results'
SEED, FOLDS, EPOCHS, HIDDEN, LR, L2 = 42, 5, 250, 64, 0.15, 0.0001


def balanced_accuracy(y, p, n):
    recalls = [float(np.mean(p[y == c] == c)) for c in range(n) if np.any(y == c)]
    return float(np.mean(recalls))


def make_folds(y, group, nclasses):
    """Greedily balance class proportions across folds without splitting clusters."""
    rng = np.random.default_rng(SEED)
    ids, inv = np.unique(group, return_inverse=True)
    counts = np.zeros((len(ids), nclasses), dtype=int)
    np.add.at(counts, (inv, y), 1)
    order = rng.permutation(len(ids))
    order = sorted(order, key=lambda i: (-np.std(counts[i]), -np.sum(counts[i])))
    per_fold = np.zeros((FOLDS, nclasses), dtype=float)
    sizes = np.zeros(FOLDS, dtype=int)
    totals = np.bincount(y, minlength=nclasses)
    group_fold = np.empty(len(ids), dtype=int)
    for i in order:
        best = None
        for fold in range(FOLDS):
            trial = per_fold.copy(); trial[fold] += counts[i]
            score = float(np.std(trial / totals, axis=0).mean())
            key = (score, sizes[fold], fold)
            if best is None or key < best[0]: best = (key, fold)
        fold = best[1]; group_fold[i] = fold
        per_fold[fold] += counts[i]; sizes[fold] += counts[i].sum()
    return group_fold[inv]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(x, y, classes, hidden, seed):
    rng = np.random.default_rng(seed)
    n, width = x.shape
    weights = n / (classes * np.bincount(y, minlength=classes))
    if not np.all(np.isfinite(weights)): raise ValueError('A training fold lacks a class')
    if hidden:
        w1 = (rng.standard_normal((width, hidden)) * np.sqrt(2 / width)).astype(np.float32)
        b1 = np.zeros(hidden, dtype=np.float32)
        w2 = (rng.standard_normal((hidden, classes)) * np.sqrt(2 / hidden)).astype(np.float32)
        b2 = np.zeros(classes, dtype=np.float32)
    else:
        w2 = np.zeros((width, classes), dtype=np.float32); b2 = np.zeros(classes, dtype=np.float32)
    history = []
    for epoch in range(EPOCHS):
        if hidden:
            z1 = x @ w1 + b1; a = np.maximum(z1, 0)
        else: a = x
        probs = softmax(a @ w2 + b2)
        sample_weights = weights[y].astype(np.float32)
        loss = -np.mean(sample_weights * np.log(np.maximum(probs[np.arange(n), y], 1e-12)))
        dz = probs.copy(); dz[np.arange(n), y] -= 1
        dz *= sample_weights[:,None] / n
        dw2 = a.T @ dz + L2*w2; db2 = dz.sum(axis=0)
        if hidden:
            dz1 = (dz @ w2.T) * (z1 > 0)
            dw1 = x.T @ dz1 + L2*w1; db1 = dz1.sum(axis=0)
            w1 -= LR*dw1; b1 -= LR*db1
        w2 -= LR*dw2; b2 -= LR*db2
        if epoch in (0, 49, 99, 149, 199, EPOCHS-1): history.append({'epoch':epoch+1,'weighted_cross_entropy':float(loss)})
    model = {'w2':w2,'b2':b2}
    if hidden: model.update(w1=w1,b1=b1)
    return model, history


def predict(x, m):
    a = np.maximum(x @ m['w1'] + m['b1'], 0) if 'w1' in m else x
    return np.argmax(a @ m['w2'] + m['b2'], axis=1)


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT/'hypothesis1_out/oof_predictions.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    ids=np.array([int(r['protein_idx']) for r in rows]); labels=[r['true'] for r in rows]
    groups=np.array([r['cluster'] for r in rows]); names=sorted(set(labels)); y=np.array([names.index(s) for s in labels])
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate protein indices')
    raw=np.load(ROOT/'hypothesis1_out/embeddings.npz')['emb']
    if min(ids)<0 or max(ids)>=len(raw): raise ValueError('Index outside embedding array')
    x=raw[ids,:raw.shape[1]//2].astype(np.float32)
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    if np.any(norms==0) or not np.isfinite(x).all(): raise ValueError('Invalid embeddings')
    x=x/norms
    folds=make_folds(y,groups,len(names)); pred_nn=np.full(len(y),-1); pred_linear=pred_nn.copy(); pred_majority=pred_nn.copy()
    metrics=[]; history={}
    for f in range(FOLDS):
        test=folds==f; tr=~test
        assert len(set(groups[tr]) & set(groups[test])) == 0
        if len(np.unique(y[test])) != len(names): raise ValueError('A test fold lacks a class')
        network, hist=train(x[tr],y[tr],len(names),HIDDEN,SEED+f)
        linear, _=train(x[tr],y[tr],len(names),0,SEED+f)
        pred_nn[test]=predict(x[test],network);pred_linear[test]=predict(x[test],linear)
        pred_majority[test]=np.argmax(np.bincount(y[tr],minlength=len(names)))
        np.savez_compressed(OUT/f'mlp_fold_{f+1}.npz',**network,classes=np.array(names),input_features=np.array([x.shape[1]]))
        history[str(f+1)]=hist
        entry={'fold':f+1,'train':int(tr.sum()),'test':int(test.sum()),'class_counts':{names[c]:int(np.sum(y[test]==c)) for c in range(len(names))}}
        for label,p in [('mlp',pred_nn),('linear_softmax',pred_linear),('majority',pred_majority)]:
            entry[label]={'balanced_accuracy':balanced_accuracy(y[test],p[test],len(names)),'accuracy':float(np.mean(y[test]==p[test]))}
        metrics.append(entry);print(json.dumps(entry),flush=True)
    summary={'task':'protein class prediction on frozen CheMLT-F segment-A embeddings','classes':names,'n':len(y),'input_dimensions':int(x.shape[1]),'folds':FOLDS,'fold_assignment':'deterministic greedy class-balanced groups; saved MMseqs2 cluster IDs','seed':SEED,'training':{'network':'768 inputs -> 64 ReLU hidden units -> 5 logits','optimizer':'full-batch gradient descent','epochs':EPOCHS,'learning_rate':LR,'l2':L2,'loss':'inverse-frequency-weighted cross entropy','trainable_encoder':False,'selection':'fixed settings, no test-fold tuning'},'fold_metrics':metrics,'pooled_out_of_fold':{name:{'balanced_accuracy':balanced_accuracy(y,p,len(names)),'accuracy':float(np.mean(y==p)),'recall_by_class':{names[c]:float(np.mean(p[y==c]==c)) for c in range(len(names))}} for name,p in [('mlp',pred_nn),('linear_softmax',pred_linear),('majority',pred_majority)]},'training_loss':history,'limitations':['Clusters and labels are reused from the prior analysis and their original source data is not included.','Protein indices must correspond to the saved embedding array; this was not independently verified against the missing sequences.','Grouped folds do not guarantee all cross-fold pairs have less than 30% identity.','No independent external test set; pretrained encoder overlap with BindingDB is unknown.']}
    (OUT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'out_of_fold_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['protein_idx','true','cluster','fold','mlp','linear_softmax','majority']);w.writerows((int(ids[i]),names[y[i]],groups[i],int(folds[i]+1),names[pred_nn[i]],names[pred_linear[i]],names[pred_majority[i]]) for i in range(len(y)))
    print(json.dumps(summary['pooled_out_of_fold'],indent=2))

if __name__=='__main__': main()
