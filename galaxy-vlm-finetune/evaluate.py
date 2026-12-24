"""Score one split of a manifest with a fine-tuned model, or with the unchanged model.

  python evaluate.py --model 4b --adapter runs/lora_4b --manifest data/ceers.csv --split test
  python evaluate.py --model 4b --manifest data/ceers.csv --split test --out runs/base_4b

Writes predictions_<split>.csv and, if the images have a class, metrics_<split>.json. It refuses to overwrite a result:
a test set should be scored once, after all settings are fixed. To classify new images, leave the class column empty.
"""
import argparse
import csv
import json
import os

import torch

from common import CLASSES, add_lora, class_first_ids, load_lora, load_model, metrics, read_manifest, score

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True, help='4b, 8b, or a Hugging Face id / local folder of a Qwen3-VL model')
ap.add_argument('--adapter', help='folder written by lora_train.py; leave out to score the unchanged model')
ap.add_argument('--manifest', required=True, help='CSV with columns unique_id, image, class, split')
ap.add_argument('--split', required=True, help='value of the split column to score')
ap.add_argument('--out', help='output folder (default: the adapter folder)')
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
A = ap.parse_args()
out = A.out or A.adapter
assert out, 'give --out when there is no --adapter'
path = f'{out}/predictions_{A.split}.csv'
assert not os.path.exists(path), f'{path} exists; choose another --out'

rows = read_manifest(A.manifest, A.split)
model_id, processor, model = load_model(A.model, torch.bfloat16, A.device)
label = model_id
if A.adapter:
    with open(f'{A.adapter}/config.json') as f:
        cfg = json.load(f)
    assert cfg['model_id'] == model_id, f"the adapter was trained on {cfg['model_id']}"
    add_lora(model, cfg['rank'], cfg['alpha'], 0.0)
    load_lora(model, torch.load(f'{A.adapter}/adapter_best.pt', weights_only=True))
    label += ' + LoRA'
res = score(model, processor, rows, class_first_ids(processor.tokenizer), A.batch)

os.makedirs(out, exist_ok=True)
with open(path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    w.writerows(res)
print(label, '|', A.split, '|', len(res), 'images | predicted', {c: sum(x['pred'] == c for x in res) for c in CLASSES})
if all(x['truth'] for x in res):
    m = metrics(res)
    with open(f'{out}/metrics_{A.split}.json', 'w') as f:
        json.dump({'model': label, A.split: m}, f, indent=1)
    print(json.dumps(m, indent=1))
print('saved', path)
