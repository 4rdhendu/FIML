---
venue: ICRA
year: 2021
repo: 4rdhendu__FIML
url: https://github.com/4rdhendu/FIML
commit: 1f22c42
paper: Fast Few-Shot Classification by Few-Iteration Meta-Learning
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/patch_fiml.py, docker/run_demo.sh, docker/fetch_cifar_fs.sh
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: "yes"
data: downloaded CIFAR-FS pickles (MetaOptNet public Google Drive file, 167 MB)
demo: meta-train FIML (ResNet-12) on CIFAR-FS with train.py and meta-test 5-way 1/5-shot with test.py; optional no-transduction and ProtoNet variants from the same code
run_command: "docker build -t osrr/4rdhendu__fiml:demo . && docker run --rm --gpus all --shm-size 8g -v <data>/CIFAR_FS:/data/CIFAR_FS:ro -e EPOCHS=12 -e BATCHES=250 -e VAL_EPISODES=500 -e TEST_EPISODES=1000 -e VARIANTS=\"fiml fiml_notrans protonet\" osrr/4rdhendu__fiml:demo"
result: partial
result_detail: "CIFAR-FS ResNet-12, reduced schedule (12x250 batches = 1/20 of 60x1000, no fine-tuning), 1000 test episodes: FIML 66.30±0.72 / 81.30±0.51 % (1/5-shot) vs paper 75.13 / 85.61; same code without transduction 65.14 / 80.71, ProtoNet head 63.15 / 80.43; ranking reproduced, absolute gap from the short schedule; default entropy weight 1e3 collapses to chance"
fixes: undefined opt.few_shot_loss_weight/classifier_loss_weight args added; TensorList forwards __torch_function__ (torch>=1.7) excluded; CPU entropy weight moved to CUDA in logged inner loss; random.sample(dict_keys) on Python 3.11; dataset dirs, batches/epoch and LR-drop epochs made configurable (patched copy in the image); initial --entropy-weight 10 instead of 1e3 (1e3 collapses)
image_size: 6.6 GB
build_minutes: 2
work_minutes: 150
date: "2026-12-14"
---

## Summary

FIML is a MetaOptNet-derived few-shot classifier: a ResNet-12 (or WRN-28-10) embedding plus a
base learner that fits a linear classifier per episode with a few unrolled steepest-descent
iterations on a meta-learned robust loss, a transductive entropy term on the query set, a
support-based initialiser and dense (per-location) classification with learned fusion. The repo
ships training/fine-tuning/test scripts but no trained weights. On this machine (one RTX 3080
Laptop, 16 GB) I meta-trained it on CIFAR-FS, the smallest benchmark in the paper, on a reduced
schedule (12 epochs x 250 batches of 16 episodes, i.e. 1/20 of the code's 60 x 1000; 40 min), and
also trained, with the same code and schedule, FIML without the transductive term and a ProtoNet
head on the same backbone. FIML reaches 66.3 % (1-shot) / 81.3 % (5-shot), below the paper's
75.13 / 85.61, but it ranks above both baselines (+1.2 / +0.6 over no-transduction, +3.2 / +0.9
over ProtoNet), matching the paper's qualitative claims. Four code rots had to be patched, and
the default initial entropy weight (1e3) makes training collapse; 10 (still learned) works.

## Repository

- `train.py`, `train_finetune.py`, `test.py` (MetaOptNet-style episodic training/testing,
  originally run on 4 GPUs), `models/dimp_heads.py` (FIML base learner), `models/fusion.py`,
  `libs/tensorlist.py` (from pytracking), `data/*.py` loaders over MetaOptNet's pickles.
- No released checkpoints; datasets via MetaOptNet's Google Drive links (CIFAR-FS still public,
  downloaded with gdown without login).
- Paper Table III (ResNet-12, CIFAR-FS 5-way): FIML 75.13±0.66 (1-shot), 85.61±0.44 (5-shot);
  MetaOptNet-SVM 72.00 / 84.20. The paper's ablation (baseline without transduction etc.) is only
  on mini/tieredImageNet.

## Steps

1. Read README and code; extracted the paper PDF (README link) for the CIFAR-FS numbers.
2. Downloaded CIFAR-FS (167 MB zip, `CIFAR_FS_{train,val,test}.pickle`) with gdown.
3. Wrote a `Dockerfile` on the local `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`
   (+ torchnet 0.0.4, visdom, h5py, qpth 0.0.18, tqdm, tensorboardX). Upstream files are copied
   into `/opt/fiml` and patched there by `docker/patch_fiml.py` at build time.
4. Errors and fixes, in order:
   - `AttributeError: opt.few_shot_loss_weight` (never defined in the parser) -> added
     `--few-shot-loss-weight` / `--classifier-loss-weight` (unused values).
   - `TypeError: no implementation found for 'torch.autograd.grad' on types that implement
     __torch_function__` -> `TensorList.__getattr__` forwarded `__torch_function__`; excluded it
     (same fix as pytracking).
   - `RuntimeError: Expected all tensors to be on the same device` in `_compute_loss` (logged
     inner losses) -> `.to(scores_q.device)` for the entropy weight.
   - `TypeError: Population must be a sequence` (`random.sample(dict_keys)`, Python 3.11) -> `list()`.
   - Hard-coded dataset paths -> `FIML_<DATASET>_DIR` env vars; 1000 batches/epoch ->
     `FIML_BATCHES_PER_EPOCH`; LR drops at epochs 20/40/50 scaled to `--num-epoch` (identical for 60).
5. First reduced run with the README hyper-parameters (`--eps 0.1 --learn-rate 0.1`, defaults
   otherwise): FIML stayed at chance (val 22.3 / 19.4 / 19.8 % after epochs 1-3). Probing on random
   input showed every query pushed to the same class by the transductive term. 2-epoch probes
   (100 batches each, val 5-shot): entropy weight 0 -> 54.5 / 63.6 %; initial weight 10 ->
   50.9 / 61.2 %; 1 -> 53.4 %; 1e3 with lr 0.01 -> still chance. Chose initial weight 10
   (learned, as in the paper).
6. Full reduced run (one container, ~2 h GPU total): FIML, FIML with the entropy term disabled
   (weight 0, not learned), ProtoNet head (`--algorithm-type Other`, no dense features); each
   12 epochs x 250 batches x 16 episodes, train-shot 15, 500 validation episodes per epoch;
   best-validation checkpoint tested on 1000 episodes (5-way, 15 queries).
7. Default `docker run` = short smoke (FIML, 6 epochs x 30 batches, 200 test episodes, ~3 min).

## Result

```
[demo] fiml meta-training wall time: 2370 s
[demo] fiml 5-way 1-shot test accuracy: 66.30 ± 0.72 % (1000 episodes, 37 s)
[demo] fiml 5-way 5-shot test accuracy: 81.30 ± 0.51 % (1000 episodes, 37 s)
[demo] fiml_notrans meta-training wall time: 2369 s
[demo] fiml_notrans 5-way 1-shot test accuracy: 65.14 ± 0.73 % (1000 episodes, 37 s)
[demo] fiml_notrans 5-way 5-shot test accuracy: 80.71 ± 0.52 % (1000 episodes, 38 s)
[demo] protonet meta-training wall time: 2229 s
[demo] protonet 5-way 1-shot test accuracy: 63.15 ± 0.74 % (1000 episodes, 23 s)
[demo] protonet 5-way 5-shot test accuracy: 80.43 ± 0.52 % (1000 episodes, 27 s)
[demo] RESULT: PASS
```

| CIFAR-FS 5-way, ResNet-12 | 1-shot | 5-shot |
|---|---|---|
| FIML, paper (Table III) | 75.13 ± 0.66 | 85.61 ± 0.44 |
| FIML, this run (1/20 schedule) | 66.30 ± 0.72 | 81.30 ± 0.51 |
| FIML without transduction, this run | 65.14 ± 0.73 | 80.71 ± 0.52 |
| ProtoNet head, this run | 63.15 ± 0.74 | 80.43 ± 0.52 |

FIML best validation (5-shot, 500 episodes) 74.49 % at epoch 8. Smoke default: FIML 41.1 / 54.7 %
after 180 batches, `[demo] RESULT: PASS`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/4rdhendu__FIML.git
cd 4rdhendu__FIML
docker build -t osrr/4rdhendu__fiml:demo .
pip install gdown && docker/fetch_cifar_fs.sh <data>/CIFAR_FS
# smoke demo (~3 min)
docker run --rm --gpus all --shm-size 8g -v <data>/CIFAR_FS:/data/CIFAR_FS:ro osrr/4rdhendu__fiml:demo
# reduced run of this log (~2 GPU-hours on an RTX 3080 Laptop)
docker run --rm --gpus all --shm-size 8g -v <data>/CIFAR_FS:/data/CIFAR_FS:ro -v <out>:/out \
  -e EPOCHS=12 -e BATCHES=250 -e VAL_EPISODES=500 -e TEST_EPISODES=1000 -e OUT_DIR=/out \
  -e VARIANTS="fiml fiml_notrans protonet" osrr/4rdhendu__fiml:demo
```

## Limitations / notes

- Training is 1/20 of the code's schedule (60 epochs x 1000 batches), on one GPU instead of four,
  and without the shot-specific fine-tuning (`train_finetune.py`); this explains most of the
  8.8 / 4.3-point gap to the paper. The full schedule would take ~13 GPU-hours here.
- The relative claims hold in this setting: the transductive term helps (+1.2 1-shot, +0.6 5-shot;
  the 1-shot gain is about the size of the 95 % CI) and FIML beats ProtoNet on the same backbone.
  MetaOptNet-SVM was not trained (qpth QP head), and the paper's inference-time comparison was
  not measured; FIML test episodes took ~37 ms each including data loading.
- With the code's default initial entropy weight (1e3) meta-training collapses to chance on
  CIFAR-FS in this environment (PyTorch 2.5); the authors' exact per-dataset settings are not in
  the repo. 10 was used instead (still learned during meta-training).
- The learned fusion weights are not saved in checkpoints (`train.py` saves embedding and head
  only), so `test.py` uses uniform fusion; the validation numbers use the learned weights.
- `test.py` defaults (`--norm-feat 0`, `--steepest-descent-iter 10`) differ from training; the demo
  passes the training values (1 and 5).
- No CPU path (`.cuda()` throughout). Peak VRAM well under 16 GB at 16 episodes/batch.
