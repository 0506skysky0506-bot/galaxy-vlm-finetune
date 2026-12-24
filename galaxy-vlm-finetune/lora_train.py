"""LoRA fine-tuning of the language model of Qwen3-VL. The vision encoder and merger stay frozen.

Trains on split=train, scores split=val after every epoch and keeps the epoch with the best balanced accuracy.
The test set is not read here. The defaults are the settings of the paper.

  python lora_train.py --model 4b --manifest data/ceers.csv --out runs/lora_4b
"""
import argparse
import csv
import json
import os
import random
import time

import torch
import transformers

from common import (LORA_TARGETS, PROMPT, add_lora, class_first_ids, device_name, load_image, load_model, lora_state,
                    metrics, prompt_messages, read_manifest, score)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--model', required=True, help='4b, 8b, or a Hugging Face id / local folder of a Qwen3-VL model')
ap.add_argument('--manifest', required=True, help='CSV with columns unique_id, image, class, split')
ap.add_argument('--out', required=True, help='output folder of this run')
ap.add_argument('--epochs', type=int, default=3)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--rank', type=int, default=8, help='LoRA r')
ap.add_argument('--alpha', type=float, default=32, help='LoRA alpha')
ap.add_argument('--dropout', type=float, default=0.05)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--only-n', type=int, help='quick check with the first N train and N val images')
ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
A = ap.parse_args()

random.seed(A.seed)
torch.manual_seed(A.seed)
assert not os.path.exists(f'{A.out}/adapter_best.pt'), f'{A.out} already has a trained adapter; choose another --out'
os.makedirs(A.out, exist_ok=True)
train_rows, val_rows = read_manifest(A.manifest, 'train')[:A.only_n], read_manifest(A.manifest, 'val')[:A.only_n]
assert all(r['class'] for r in train_rows + val_rows), 'every train and val image needs a class'
print('train', len(train_rows), '| val', len(val_rows))

model_id, processor, model = load_model(A.model, torch.bfloat16, A.device)
n_wrapped = add_lora(model, A.rank, A.alpha, A.dropout)
params = [p for p in model.parameters() if p.requires_grad]
n_train, n_all = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
print(f'{model_id} | LoRA on {n_wrapped} layers | trainable {n_train:,} of {n_all:,} parameters ({100 * n_train / n_all:.2f}%)')
tok = processor.tokenizer
first_ids = class_first_ids(tok)


def encode_example(row):
    """Prompt tokens get the label -100 (no loss), so only the answer tokens are learned."""
    msgs = prompt_messages(load_image(row))
    answer = [{'role': 'assistant', 'content': [{'type': 'text', 'text': row['class']}]}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt')
    full = processor.apply_chat_template(msgs + answer, tokenize=True, return_dict=True, return_tensors='pt')
    n, ids = prompt['input_ids'].shape[1], full['input_ids'][0]
    assert torch.equal(ids[:n], prompt['input_ids'][0]), 'chat template: the prompt is not the start of the conversation'
    assert int(ids[n]) in first_ids[row['class']], 'the answer does not start with the class word'
    labels = ids.clone()
    labels[:n] = -100
    ex = {'input_ids': ids, 'labels': labels, 'attention_mask': torch.ones_like(ids)}
    if 'mm_token_type_ids' in full:                     # transformers 5 needs this for the image position encoding
        ex['mm_token_type_ids'] = full['mm_token_type_ids'][0]
    return ex, full['pixel_values'], full['image_grid_thw']


def collate(rows):
    exs, pixels, grids = zip(*[encode_example(r) for r in rows])
    fill = {'input_ids': tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id, 'labels': -100}
    out = {k: torch.nn.utils.rnn.pad_sequence([e[k] for e in exs], batch_first=True, padding_value=fill.get(k, 0))
           for k in exs[0]}                             # right padding
    return {**out, 'pixel_values': torch.cat(pixels), 'image_grid_thw': torch.cat(grids)}


opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.0)
total = A.epochs * ((len(train_rows) + A.batch - 1) // A.batch)
warm = max(1, int(0.05 * total))                        # linear warm-up over 5% of the steps, then linear decay
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
with open(f'{A.out}/config.json', 'w') as f:
    json.dump({'model_id': model_id, 'epochs': A.epochs, 'lr': A.lr, 'batch': A.batch, 'rank': A.rank, 'alpha': A.alpha,
               'dropout': A.dropout, 'seed': A.seed, 'prompt': PROMPT, 'lora_targets': LORA_TARGETS,
               'trainable_params': n_train, 'total_params': n_all, 'n_train': len(train_rows), 'n_val': len(val_rows),
               'torch': torch.__version__, 'transformers': transformers.__version__, 'device': device_name(A.device)}, f, indent=1)

history = [{'epoch': 0, 'val': metrics(score(model, processor, val_rows, first_ids))}]     # before training
print('epoch 0 (before training) val', history[0]['val'], flush=True)
best, step, t0 = -1.0, 0, time.time()
with open(f'{A.out}/train_log.csv', 'w', newline='') as log:
    writer = csv.writer(log)
    writer.writerow(['epoch', 'step', 'loss', 'lr', 'seconds'])
    for ep in range(1, A.epochs + 1):
        model.train()
        order = train_rows[:]
        random.shuffle(order)
        running = []
        for i in range(0, len(order), A.batch):
            batch = {k: v.to(model.device) for k, v in collate(order[i:i + A.batch]).items()}
            labels = batch.pop('labels')
            logits = model(**batch).logits.float()
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
                                                     ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running.append(loss.item())
            if step % 10 == 0 or step == 1:
                line = [ep, step, round(sum(running) / len(running), 4), f'{sched.get_last_lr()[0]:.2e}', round(time.time() - t0)]
                running = []
                writer.writerow(line)
                log.flush()
                print(f'epoch {ep} step {step}/{total} loss {line[2]} lr {line[3]} {line[4]}s', flush=True)
        val = metrics(score(model, processor, val_rows, first_ids))
        history.append({'epoch': ep, 'val': val})
        print(f'epoch {ep} val', val, flush=True)
        if val['balanced_accuracy'] > best:
            best = val['balanced_accuracy']
            torch.save(lora_state(model), f'{A.out}/adapter_best.pt')
            with open(f'{A.out}/best.json', 'w') as f:
                json.dump({'best_epoch': ep, 'val': val}, f, indent=1)
        with open(f'{A.out}/val_history.json', 'w') as f:
            json.dump(history, f, indent=1)
print('done. best val balanced accuracy', best, '| outputs in', A.out)
