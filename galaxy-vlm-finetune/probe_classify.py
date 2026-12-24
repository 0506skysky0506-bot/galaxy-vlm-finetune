"""Linear probe, step 2 (CPU, one to two minutes): multinomial logistic regression on the features of step 1.

Fitted on split=train. The regularisation strength C is chosen on split=val by balanced accuracy, and the chosen model
is then scored on split=test. Classes are weighted so that rare classes count as much as common ones. The objective is
the one of sklearn LogisticRegression(C=C, class_weight='balanced') on features standardised with the training set.

  python probe_classify.py runs/probe_4b
"""
import csv
import json
import sys

import numpy as np
import torch

from common import CLASSES, metrics

C_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def fit(Z, Y, class_w, C):
    """Minimise C * sum(w_i * loss_i) + 0.5 * |W|^2."""
    W = torch.zeros(Z.shape[1], len(CLASSES), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(len(CLASSES), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=500, tolerance_grad=1e-7, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = C * torch.nn.functional.cross_entropy(Z @ W + b, Y, weight=class_w, reduction='none').sum() + 0.5 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    folder = sys.argv[1]
    d = np.load(f'{folder}/features.npz')
    X, y, split, ids = d['X'].astype(np.float64), d['label'], d['split'], d['ids']
    masks = {s: split == s for s in ('train', 'val', 'test')}
    assert all(m.any() for m in masks.values()), 'the manifest needs train, val and test rows'
    tr = masks['train']
    Z = torch.tensor((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-8))
    Y = torch.tensor([CLASSES.index(v) for v in y])
    counts = np.bincount(Y[tr].numpy(), minlength=len(CLASSES))
    assert counts.all(), 'every class needs training galaxies'
    class_w = torch.tensor(tr.sum() / (len(CLASSES) * counts))

    def results(Wb, s):
        pred = (Z[masks[s]] @ Wb[0] + Wb[1]).argmax(1).tolist()
        return [{'unique_id': str(i), 'truth': str(t), 'pred': CLASSES[p]} for i, t, p in zip(ids[masks[s]], y[masks[s]], pred)]

    models = {C: fit(Z[tr], Y[tr], class_w, C) for C in C_GRID}
    val = {C: metrics(results(m, 'val')) for C, m in models.items()}
    for C, m in val.items():
        print(f"C={C:<6} val accuracy {m['accuracy']} balanced {m['balanced_accuracy']}")
    best = max(C_GRID, key=lambda C: val[C]['balanced_accuracy'])
    res = results(models[best], 'test')
    out = {'model': f"{d['model_id']} linear probe", 'best_C': best, 'val': val[best], 'test': metrics(res)}
    print(json.dumps(out, indent=1))
    with open(f'{folder}/metrics_test.json', 'w') as f:
        json.dump(out, f, indent=1)
    with open(f'{folder}/predictions_test.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
