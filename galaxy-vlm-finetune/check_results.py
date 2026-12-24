"""Recompute the tables of the paper from the saved predictions in results/ and the public labels. No GPU needed.

  python check_results.py

The predictions are stored without the human labels; the labels are downloaded from the catalogue of Ferreira et al.
"""
import csv
import os

from common import metrics
from prepare_ceers import HERE, get_catalogue

cat = get_catalogue()
print(f"{'model':9} {'set':7} {'n':>4} {'accuracy':>15} {'balanced':>9}   recall disk / spheroid / peculiar")
for split in ('test', 'f444w'):
    for name in ('base_4b', 'probe_4b', 'lora_4b', 'base_8b', 'probe_8b', 'lora_8b'):
        path = os.path.join(HERE, 'results', name, f'predictions_{split}.csv')
        if not os.path.isfile(path):
            continue                                    # the probe was not run on the F444W images
        with open(path, newline='') as f:
            res = [{**r, 'truth': cat[r['unique_id']]['class']} for r in csv.DictReader(f)]
        m = metrics(res)
        print(f"{name:9} {split:7} {m['n']:4} {m['accuracy']:.3f} +/- {m['accuracy_95ci']:.3f} {m['balanced_accuracy']:9.3f}   "
              f"{m['recall_disk']:.3f} / {m['recall_spheroid']:.3f} / {m['recall_peculiar']:.3f}   {m['confusion_rows_truth_cols_pred']}")

print('\nambiguous galaxies (tied votes, so there is no correct class)')
for name in ('base_4b', 'lora_4b', 'base_8b', 'lora_8b'):
    with open(os.path.join(HERE, 'results', name, 'predictions_ambiguous.csv'), newline='') as f:
        rows = [r for r in csv.DictReader(f) if float(cat[r['unique_id']]['num_good_votes'] or 0) > 0]   # 2 of 430 have no valid vote
    n = {c: sum(r['pred'] == c for r in rows) for c in ('disk', 'peculiar', 'spheroid')}
    sure = sum(max(float(r[f'pw_{c}']) for c in n) > 0.9 for r in rows) / len(rows)
    print(f'{name:9} n {len(rows)} | answers {n} | highest probability above 0.9: {sure:.2f}')
