"""Linear probe, step 1 (GPU): one feature vector per image from the frozen vision encoder and merger.

A 64x64 image gives 64 visual tokens, which are averaged. The language model is not used and nothing is trained.

  python probe_extract.py --model 4b --manifest data/ceers.csv --out runs/probe_4b
"""
import argparse
import os

import numpy as np
import torch
import transformers

from common import load_image, load_model, read_manifest


def to_per_image(out, n_tokens):
    """get_image_features returns different containers in different transformers versions.
    Return a list of (tokens x dim) tensors, one per image."""
    if getattr(out, 'pooler_output', None) is not None:
        out = out.pooler_output
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], (list, tuple)):
        out = out[0]                                    # (image features, deepstack features) -> image features
    if torch.is_tensor(out):
        out = torch.split(out, n_tokens)
    assert [len(x) for x in out] == n_tokens, 'unexpected output of get_image_features in this transformers version'
    return list(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='4b, 8b, or a Hugging Face id / local folder of a Qwen3-VL model')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    A = ap.parse_args()

    rows = read_manifest(A.manifest)
    model_id, processor, model = load_model(A.model, torch.float16 if A.device == 'cuda' else torch.float32, A.device)
    model.eval()
    merge = processor.image_processor.merge_size
    feats = []
    for i in range(0, len(rows), A.batch):
        chunk = rows[i:i + A.batch]
        enc = processor.image_processor(images=[load_image(r) for r in chunk], return_tensors='pt')
        thw = enc['image_grid_thw']
        n_tokens = [int(t.prod()) // merge ** 2 for t in thw]
        with torch.no_grad():
            out = model.get_image_features(pixel_values=enc['pixel_values'].to(model.device, model.dtype),
                                           image_grid_thw=thw.to(model.device))
        feats += [e.float().mean(0).cpu().numpy() for e in to_per_image(out, n_tokens)]
        print(f'{len(feats)}/{len(rows)}', flush=True)
    X = np.stack(feats)
    assert np.isfinite(X).all(), 'NaN or inf in the features'
    os.makedirs(A.out, exist_ok=True)
    np.savez_compressed(f'{A.out}/features.npz', X=X, model_id=model_id, transformers=transformers.__version__,
                        **{k: np.array([r[c] for r in rows]) for k, c in (('ids', 'unique_id'), ('split', 'split'), ('label', 'class'))})
    print('saved', f'{A.out}/features.npz', X.shape)
