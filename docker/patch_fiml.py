"""Apply the replication fixes to a copy of the FIML sources (used at image build time).

- dataset directories come from environment variables (FIML_<NAME>_DIR) instead of
  the authors' hard-coded home paths;
- train.py / train_finetune.py read opt.few_shot_loss_weight and
  opt.classifier_loss_weight, which the parser never defines (AttributeError);
- batches per epoch (hard-coded 1000) can be reduced with FIML_BATCHES_PER_EPOCH;
- libs/tensorlist.py: TensorList forwards every torch.Tensor attribute, including
  __torch_function__, which makes torch >= 1.7 reject it in torch.autograd.grad
  (same fix as in pytracking);
- models/dimp_heads.py: the logged inner losses mix a CPU entropy weight with CUDA
  scores (the optimisation step itself already uses .to(query.device));
- data/*.py: random.sample() on dict_keys, rejected since Python 3.11;
- the step learning-rate schedule (drops at epochs 20/40/50 of 60) is scaled to
  --num-epoch, so a shortened run keeps the same shape (identical for 60 epochs).
"""
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])

for f in sorted((root / "data").glob("*.py")):
    src = f.read_text()
    new = re.sub(
        r"^_(\w+)_DATASET_DIR = ('[^']*')",
        lambda m: "_%s_DATASET_DIR = os.environ.get('FIML_%s_DIR', %s)" % (m.group(1), m.group(1), m.group(2)),
        src, flags=re.M)
    new = new.replace("random.sample(labelIds, sample_size)", "random.sample(list(labelIds), sample_size)")
    if new != src:
        f.write_text(new)
        print("patched dataset dir:", f.name)

EXTRA_ARGS = (
    "    parser.add_argument('--few-shot-loss-weight', type=float, default=1.0)\n"
    "    parser.add_argument('--classifier-loss-weight', type=float, default=0.0)\n"
    "    opt = parser.parse_args()\n")

for name in ("train.py", "train_finetune.py"):
    f = root / name
    src = f.read_text()
    src = src.replace("    opt = parser.parse_args()\n", EXTRA_ARGS, 1)
    src = src.replace("epoch_size=opt.episodes_per_batch * 1000,",
                      "epoch_size=opt.episodes_per_batch * int(os.environ.get('FIML_BATCHES_PER_EPOCH', '1000')),")
    for k in (20, 40, 50):
        src = src.replace("e < %d + opt.stop_class_iter" % k,
                          "e < opt.num_epoch * %d / 60.0 + opt.stop_class_iter" % k, 1)
    f.write_text(src)
    print("patched", name)

f = root / "libs" / "tensorlist.py"
src = f.read_text()
src = src.replace("        if not hasattr(torch.Tensor, name):",
                  "        if name == '__torch_function__' or not hasattr(torch.Tensor, name):", 1)
f.write_text(src)
print("patched", f.name)

f = root / "models" / "dimp_heads.py"
src = f.read_text()
src = src.replace("entropy_weight = self.entropy_weight / scores_q.shape[1]",
                  "entropy_weight = self.entropy_weight.to(scores_q.device) / scores_q.shape[1]", 1)
f.write_text(src)
print("patched", f.name)
