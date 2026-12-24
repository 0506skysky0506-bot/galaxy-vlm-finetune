# Fine-tuning a vision-language model for galaxy morphology

Scripts for classifying galaxy images as **disk**, **spheroid** or **peculiar** with Qwen3-VL (4B and 8B). There are two experiments:

1. **Linear probe.** A logistic regression on the features of the frozen vision encoder. It tests whether the unchanged model already "sees" the information needed for the three classes.
2. **LoRA fine-tuning.** The language model is trained to answer with the right class word. The vision encoder stays frozen, and only 0.37% (4B) or 0.25% (8B) of the parameters are trained.

The scripts were written for JWST CEERS cutouts with the visual classifications of [Ferreira et al. (2023)](https://arxiv.org/abs/2210.01110), but they work with any labelled images (see [Use your own images](#use-your-own-images)).

## Results

563 CEERS galaxies on which all six human classifiers agreed. Uncertainties are 95% confidence intervals.

| Method | Labelled galaxies used | 4B accuracy | 4B balanced | 8B accuracy | 8B balanced |
|---|---|---|---|---|---|
| Unchanged model, same prompt | 0 | 0.503 ± 0.041 | 0.643 | 0.446 ± 0.041 | 0.548 |
| Linear probe | 2630 | 0.877 ± 0.027 | 0.901 | 0.895 ± 0.025 | 0.918 |
| LoRA fine-tuning | 2630 | 0.908 ± 0.024 | 0.906 | 0.934 ± 0.020 | 0.935 |

Balanced accuracy is the mean of the three recalls. `python check_results.py` recomputes these numbers, and those for the F444W images and the ambiguous galaxies, from the saved predictions. It needs no GPU and no images.

The "unchanged model" row uses the one-word prompt of the fine-tuning experiment, so it is not the same as a zero-shot run with a prompt that also asks for a reason.

## What is in this repository

| File | What it does |
|---|---|
| `prepare_ceers.py` | Downloads the public catalogue and writes the list of images, labels and train/val/test split |
| `probe_extract.py` | Linear probe, step 1: one feature vector per image (GPU) |
| `probe_classify.py` | Linear probe, step 2: logistic regression (CPU) |
| `lora_train.py` | LoRA fine-tuning (GPU) |
| `evaluate.py` | Classifies images with the fine-tuned or the unchanged model (GPU) |
| `check_results.py` | Recomputes the results from the saved predictions |
| `common.py` | Shared code: classes, prompt, LoRA, scoring, metrics |
| `data/ceers_split_ids.csv` | Which galaxy is in which set |
| `results/` | Our predictions, settings and training logs |
| `slurm/job.sh` | Example job script for a cluster |

## Installation

```bash
git clone https://github.com/0506skysky0506-bot/galaxy-vlm-finetune.git
cd galaxy-vlm-finetune
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The model is downloaded from Hugging Face on first use (about 9 GB for 4B, twice that for 8B). We used one NVIDIA L40S GPU (48 GB), Python with PyTorch 2.15 and transformers 5.22. Training took about 6 minutes for 4B and 11 minutes for 8B. `--device cpu` works for `evaluate.py` but is slow (about 2 seconds per image for 4B).

## Use your own images

Write a CSV file with four columns. Image paths are relative to the CSV file.

```
unique_id,image,class,split
g001,images/g001.png,disk,train
g002,images/g002.png,peculiar,val
g003,images/g003.png,spheroid,test
```

Then train on `train` and `val`, and score `test` once at the end:

```bash
python lora_train.py --model 4b --manifest my_images.csv --out runs/my_run
python evaluate.py   --model 4b --manifest my_images.csv --split test --adapter runs/my_run
```

To classify images without labels, leave the `class` column empty and run only `evaluate.py`. The answers and the probability of each class are written to `predictions_<split>.csv`.

All images must have the same size. The prompt in `common.py` describes 64x64 JWST colour images, so change `PROMPT` if yours are different. Other classes can be set in `CLASSES` in the same file. After either change the model has to be trained again.

Use `--only-n 16 --epochs 1` for a quick check before a full training run.

## Reproduce the CEERS experiment

**The images are not in this repository.** They are 64x64 RGB cutouts (F277W + F356W + F444W) that were given to us for this project, and we do not have permission to share them. With a folder of them, named `<unique_id>.png`:

```bash
python prepare_ceers.py --rgb-dir /path/to/rgb_png        # writes data/ceers.csv

python probe_extract.py  --model 4b --manifest data/ceers.csv --out runs/probe_4b
python probe_classify.py runs/probe_4b

python lora_train.py --model 4b --manifest data/ceers.csv --out runs/lora_4b
python evaluate.py   --model 4b --manifest data/ceers.csv --split test --adapter runs/lora_4b
python evaluate.py   --model 4b --manifest data/ceers.csv --split test --out runs/base_4b   # unchanged model
```

Replace `4b` with `8b` for the larger model. `prepare_ceers.py` compares the images with ours and says so if they differ. Cutouts you make yourself from the public [CEERS mosaics](https://archive.stsci.edu/hlsp/ceers) will not be identical, so expect somewhat different numbers.

On a cluster with Slurm, put `sbatch slurm/job.sh` in front of a command.

### Data split

| Set | Galaxies | Disk / peculiar / spheroid | Selection |
|---|---|---|---|
| train | 2630 | 1300 / 852 / 478 | A majority class, but the classifiers did not all agree |
| val | 150 | 57 / 56 / 37 | Other galaxies with an unambiguous class, and 30 development galaxies |
| test | 563 | 323 / 199 / 41 | All six classifiers chose the same class |
| ambiguous | 430 | no class | Tied votes; 2 have no valid vote and are left out of the results |

Only the EGS field is used. The validation set chooses the regularisation strength of the probe and the best epoch of the LoRA run. The test set was scored once per model.

### Settings of the LoRA runs

r = 8, alpha = 32, dropout 0.05, learning rate 1e-4 (linear warm-up over 5% of the steps, then linear decay to 0), batch size 8, 3 epochs, AdamW without weight decay, gradient clipping at 1.0, bfloat16, seed 0. These are the defaults of `lora_train.py`.

The class is read from the probabilities of the three class words at the first answer token, not from generated text.

## Limitations

- The training galaxies are the ones the classifiers disagreed on and the test galaxies are the ones they agreed on. The test set is therefore easier than the full sample, and the accuracy does not apply to all galaxies.
- The probe and LoRA use 2630 labels and the unchanged model uses none, so the comparison is not between equal conditions.
- On single-band F444W images of the same galaxies, the accuracy of the fine-tuned models is 12 to 17 points lower.
- The results come from one field and one training seed per model. GPU training is not reproducible to the last digit.

## Data and credits

- **Labels:** Ferreira et al. (2023), ApJ 955, 94, from [CEERS_EPOCHS_MORPHO](https://github.com/astroferreira/CEERS_EPOCHS_MORPHO). That repository has no licence, so the catalogue is downloaded from there and not copied here. Please cite the paper if you use the labels.
- **Images:** JWST observations of the CEERS survey (Finkelstein et al. 2025).
- **Models:** [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- **LoRA:** [Hu et al. (2021)](https://arxiv.org/abs/2106.09685).
