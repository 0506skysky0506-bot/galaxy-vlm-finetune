"""Shared pieces: classes, prompt, manifest reading, LoRA, scoring and metrics.

LoRA is written out by hand (following Hu et al. 2021, arXiv:2106.09685), so only torch and transformers are needed.
"""
import csv
import math
import os

import torch
import torch.nn as nn
from PIL import Image

MODELS = {'4b': 'Qwen/Qwen3-VL-4B-Instruct', '8b': 'Qwen/Qwen3-VL-8B-Instruct'}

# To use other classes or other images, change CLASSES and PROMPT, then retrain. The first token of each class word
# must be different, because the answer is read from the first answer token (class_first_ids checks this).
CLASSES = ['disk', 'spheroid', 'peculiar']
PROMPT = ("This is a JWST NIRCam colour image from the CEERS survey. The image is small (64x64 pixels) and faint.\n\n"
          "What is the galaxy's morphology in this image? Choose one: disk, peculiar, or spheroid\n"
          "Answer with one word.")

# LoRA goes on every linear layer of the language model. The vision encoder and the merger stay frozen.
LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


# ---------------------------------------------------------------- data

def read_manifest(path, split=None):
    """Read a CSV with columns unique_id, image, class, split. Relative image paths are relative to the CSV file."""
    here = os.path.dirname(os.path.abspath(path))
    with open(path, newline='') as f:
        rows = [r for r in csv.DictReader(f) if split is None or r['split'] == split]
    assert rows, f'{path}: no rows' + (f' with split={split}' if split else '')
    for r in rows:
        r['path'] = os.path.join(here, r['image'])      # an absolute path in the CSV is kept as it is
        assert r['class'] in CLASSES + [''], f"{r['unique_id']}: unknown class {r['class']!r}"
    missing = [r['path'] for r in rows if not os.path.isfile(r['path'])]
    assert not missing, f'{len(missing)} images missing, e.g. {missing[:3]}'
    return rows


def load_image(row):
    return Image.open(row['path']).convert('RGB')       # the CEERS images are RGBA


# ---------------------------------------------------------------- model

def load_model(name, dtype=torch.bfloat16, device='cuda'):
    """Return (model id, processor, model) for a key of MODELS or for a Hugging Face id / local folder."""
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForMultimodalLM as AutoVLM
    except ImportError:
        from transformers import AutoModelForImageTextToText as AutoVLM
    if device == 'cuda':
        assert torch.cuda.is_available(), 'No GPU visible. Run this on a GPU machine or inside a GPU job.'
    model_id = MODELS.get(name, name)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoVLM.from_pretrained(model_id, dtype=dtype).to(device)
    return model_id, processor, model


def device_name(device):
    return torch.cuda.get_device_name(0) if device == 'cuda' else device


# ---------------------------------------------------------------- LoRA

class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x.  W is frozen; only A (r x in) and B (out x r) are trained.
    B starts at zero, so before training the model is exactly the original model."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        lora = (self.drop(x).float() @ self.A.t()) @ self.B.t()
        return self.base(x) + (self.scale * lora).to(x.dtype)


def add_lora(model, r, alpha, dropout):
    """Freeze everything, then wrap the linear layers of the language model. Returns the number of wrapped layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and 'language_model' in n and n.split('.')[-1] in LORA_TARGETS]
    assert targets, 'no linear layers found in the language model: module names changed?'
    assert not any('visual' in n for n, _ in targets)
    for name, lin in targets:
        parent_name, child = name.rsplit('.', 1)
        setattr(model.get_submodule(parent_name), child, LoRALinear(lin, r, alpha, dropout))
    return len(targets)


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_lora(model, state):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(state) == set(params), 'the adapter does not match the model'
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))


# ---------------------------------------------------------------- prompt and scoring

def prompt_messages(img):
    return [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': PROMPT}]}]


def class_first_ids(tok):
    """First token of each class word, with and without a capital letter and a leading space."""
    ids = {}
    for c in CLASSES:
        ids[c] = {tok.encode(v, add_special_tokens=False)[0] for v in (c, c.capitalize(), ' ' + c, ' ' + c.capitalize())}
    everything = [t for s in ids.values() for t in s]
    assert len(everything) == len(set(everything)), 'two classes start with the same token; choose other class words'
    return ids


@torch.no_grad()
def score(model, processor, rows, first_ids, batch=32):
    """For each image, the probability of each class word as the first answer token, rescaled to sum to 1 over the
    classes. pw_mass is the sum before rescaling: close to 1 means the model answers with a class word."""
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        encs = [processor.apply_chat_template(prompt_messages(load_image(r)), add_generation_prompt=True,
                                              tokenize=True, return_dict=True, return_tensors='pt') for r in chunk]
        lens = {e['input_ids'].shape[1] for e in encs}
        assert len(lens) == 1, 'images in one batch must all have the same size (the CEERS images are 64x64)'
        inputs = {k: torch.cat([e[k] for e in encs]) for k in ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw')}
        if 'mm_token_type_ids' in encs[0]:              # transformers 5 needs this for the image position encoding
            inputs['mm_token_type_ids'] = torch.cat([e['mm_token_type_ids'] for e in encs])
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        p = torch.softmax(model(**inputs).logits[:, -1].float(), -1)
        for r, pi in zip(chunk, p):
            pw = [float(sum(pi[t] for t in first_ids[c])) for c in CLASSES]
            mass = sum(pw) or 1.0
            pw = [x / mass for x in pw]
            pred = CLASSES[max(range(len(CLASSES)), key=lambda k: pw[k])]
            out.append({'unique_id': r['unique_id'], 'truth': r['class'], 'pred': pred,
                        **{f'pw_{c}': round(x, 4) for c, x in zip(CLASSES, pw)}, 'pw_mass': round(mass, 4)})
    return out


def metrics(res):
    """Accuracy, balanced accuracy (mean of the recalls), recall per class and confusion matrix."""
    conf = [[sum(x['truth'] == t and x['pred'] == p for x in res) for p in CLASSES] for t in CLASSES]
    rec = [row[i] / sum(row) if sum(row) else float('nan') for i, row in enumerate(conf)]
    acc = sum(conf[i][i] for i in range(len(CLASSES))) / len(res)
    return {'n': len(res), 'accuracy': round(acc, 3), 'accuracy_95ci': round(1.96 * math.sqrt(acc * (1 - acc) / len(res)), 3),
            'balanced_accuracy': round(sum(rec) / len(rec), 3),
            **{f'recall_{c}': round(v, 3) for c, v in zip(CLASSES, rec)},
            'confusion_rows_truth_cols_pred': conf}
