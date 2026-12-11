"""Hybrid image + metadata skin-lesion classifier (Phase 2).

Ehsan's original MSc model was a hybrid: it used the lesion image AND
patient information (symptoms). The symptom data was lost with his old
computer, so this is the honest, reproducible first step toward that
idea: the image branch plus a metadata branch built from the patient
information HAM10000 actually ships — age, sex and lesion localisation.

Architecture
------------
- Image branch: a ResNet-18 backbone taken from the finished Phase 1
  checkpoint (checkpoints/resnet18_best.pt). Frozen at first, so only
  the small new layers are trained; --unfreeze also trains the last
  ResNet block (layer4) at a lower learning rate.
- Metadata branch: a small MLP over the 20-number metadata vector
  produced by common.MetadataEncoder (age + missing flag, sex one-hot,
  lesion-site one-hot). Missing ages and unknown sites are handled
  inside the encoder.
- Fusion: the 512 image features and the 32 metadata features are
  concatenated and passed through one final layer for the 7 classes.

Usage (run from ~/workspace/msc-rebuild/phase2/)
------------------------------------------------
Smoke test (fast, ~1 epoch on 160 training images):
    ../venv/bin/python hybrid_model.py --mode train --limit 160 --epochs 1
    ../venv/bin/python hybrid_model.py --mode eval --limit 48

Full run (after the four base models finish — this is real training
and takes a while on CPU, so do not start it while another model
is still training):
    ../venv/bin/python hybrid_model.py --mode both --epochs 6
    ../venv/bin/python hybrid_model.py --mode both --epochs 6 --unfreeze

Outputs (into phase2/outputs/):
    hybrid_best.pt       best FROZEN checkpoint (state dict + encoder)
    hybrid_history.jsonl one line per frozen epoch
    hybrid_eval.json     frozen test accuracy, per-class metrics, CM
    hybrid_unfreeze_best.pt / _history.jsonl / _eval.json
                         same three files for the --unfreeze run, kept
                         SEPARATE on purpose (8 Dec 2026): the two runs
                         used to share one hybrid_best.pt, so the
                         unfreeze run overwrote the frozen checkpoint
                         while hybrid_eval.json still held the frozen
                         numbers — the API then served mid-training
                         unfreeze predictions labelled with the frozen
                         (leaky-split) numbers. Frozen keeps the plain names so
                         predict.py and the Flask API need no change.
"""
# Step 1: imports.
#   argparse/json/time/pathlib: options, result files, timing.
#   numpy/pandas: metrics and the split CSVs.
#   torch: the network, optimiser and data loading.
#   sklearn.metrics: per-class precision/recall/F1 and confusion matrix.
#   common: the shared Phase 2 helpers (metadata encoder, datasets,
#   checkpoint loading). sys.path is extended first so `from common`
#   works when the script is run from the phase2/ folder.
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES, LABEL2IDX, OUT, HybridDataset, MetadataEncoder,
    default_checkpoint, load_backbone, load_split,
)


class HybridNet(nn.Module):
    """Image features + metadata features -> 7 lesion classes."""

    def __init__(self, backbone, feat_dim, meta_dim, hidden=64,
                 dropout=0.2, freeze_backbone=True):
        super().__init__()
        self.backbone = backbone
        # Step 2: freeze the image backbone by default.
        #   WHY: the ResNet-18 backbone already learned to read lesion
        #   images in Phase 1. Freezing it means only the small new layers
        #   are trained, which is fast and cannot damage the pre-trained
        #   features. --unfreeze (see build_hybrid) relaxes this for the
        #   last ResNet block only.
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        # Step 3: the metadata branch — a small MLP.
        #   WHY small: the metadata vector is only 20 numbers (age, sex,
        #   lesion site), so a 20 -> 64 -> 32 network is enough. Dropout
        #   (0.2) randomly switches off 20% of the hidden units during
        #   training, which stops the branch memorising the training set.
        self.meta = nn.Sequential(
            nn.Linear(meta_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 32),
            nn.ReLU(),
        )
        # Step 4: the fusion head.
        #   The 512 image features and the 32 metadata features are
        #   concatenated into one 544-number vector, and a single linear
        #   layer maps it to the 7 lesion classes.
        self.head = nn.Linear(feat_dim + 32, len(CLASSES))

    def forward(self, x, m):
        img_feat = self.backbone(x)            # B x feat_dim
        meta_feat = self.meta(m)               # B x 32
        return self.head(torch.cat([img_feat, meta_feat], dim=1))


def build_hybrid(checkpoint_path, encoder, device, unfreeze=False):
    """Build a HybridNet on top of the finished Phase 1 checkpoint."""
    # Load the ResNet-18 backbone (final layer stripped, so it returns
    # 512 image features) and wrap it with the metadata branch + head.
    backbone, feat_dim = load_backbone("resnet18", checkpoint_path, device)
    model = HybridNet(backbone, feat_dim, encoder.dim(),
                      freeze_backbone=not unfreeze)
    return model.to(device)


def train_hybrid(args):
    """Train the hybrid model; return the path of the best checkpoint."""
    device = torch.device("cpu")
    torch.set_num_threads(2)
    train_df = load_split("train")
    val_df = load_split("val")
    # Step 5: smoke-test mode.
    #   --limit N trains on a random sample of N training images (seed
    #   42, so the same sample every time). This is only for checking
    #   the code runs end to end — its accuracy is meaningless.
    if args.limit:
        train_df = train_df.sample(n=min(args.limit, len(train_df)),
                                   random_state=42)
        print(f"smoke run: using {len(train_df)} training images")
    # Step 6: fit the metadata encoder on the FULL training split (not
    #   the smoke sample) so the median age and lesion-site list are the
    #   real ones, then build the model on the Phase 1 checkpoint.
    encoder = MetadataEncoder().fit(load_split("train"))
    print(f"metadata vector: {encoder.dim()} numbers "
          f"(age, sex, {len(encoder.loc_values)} lesion sites)")

    model = build_hybrid(args.checkpoint, encoder, device,
                         unfreeze=args.unfreeze)
    train_ds = HybridDataset(train_df, encoder, size=224, train=True)
    # Step 7: class-weighted sampling, same as train.py.
    #   WHY: nv is most of the 7,989 training images and df is only ~90.
    #   Without weighting, most batches would be almost all nevus and
    #   the model would barely learn the rare classes. Weight 1 / class
    #   count makes every class equally likely in a batch.
    counts = train_df["dx"].value_counts()
    weights = [1.0 / counts[c] for c in train_df["dx"]]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              sampler=sampler, num_workers=0)
    val_loader = DataLoader(HybridDataset(val_df, encoder, size=224),
                            batch_size=args.batch, num_workers=0)

    # Step 8: two learning rates.
    # Head + metadata branch learn fast; the ResNet block (if unfrozen)
    # learns slowly so it does not forget what Phase 1 taught it.
    head_params = (list(model.meta.parameters())
                   + list(model.head.parameters()))
    param_groups = [{"params": head_params, "lr": 1e-3}]
    if args.unfreeze:
        param_groups.append({"params": list(model.backbone.layer4.parameters()),
                             "lr": 1e-4})
    opt = torch.optim.Adam(param_groups)
    # Cosine schedule: the learning rate decays smoothly to near zero
    # over the run, helping the model settle at the end of training.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    # Step 8a: separate output files per run (frozen vs unfreeze).
    #   WHY: the two runs used to share hybrid_best.pt / hybrid_eval.json,
    #   so the unfreeze run overwrote the frozen checkpoint while the eval
    #   file still held the frozen numbers. The frozen run keeps the plain
    #   names (predict.py and the Flask API read those); the unfreeze run
    #   gets its own suffixed files.
    suffix = "_unfreeze" if args.unfreeze else ""
    best_path = OUT / f"hybrid{suffix}_best.pt"
    hist_path = OUT / f"hybrid{suffix}_history.jsonl"
    eval_path = OUT / f"hybrid{suffix}_eval.json"
    # Step 8b: resume support (added 8 Dec 2026).
    #   WHY: this VM restarts often (deployments), and every restart
    #   used to throw the hybrid training back to epoch 0. After each
    #   epoch we now save the full training state (model, optimiser,
    #   scheduler, epoch number, best accuracy) to a resume file, and a
    #   fresh start picks it up and continues from the next epoch.
    #   Frozen and unfrozen runs use separate resume files, and smoke
    #   runs (--limit) never resume, so a toy run can never hijack a
    #   real one. The resume file is deleted when training finishes.
    resume_path = OUT / ("hybrid_resume_unfreeze.pt" if args.unfreeze
                         else "hybrid_resume.pt")
    start_ep = 0
    if args.limit is None and resume_path.exists():
        try:
            saved = torch.load(resume_path, map_location=device)
            if (saved.get("epochs") == args.epochs
                    and saved.get("unfreeze") == args.unfreeze
                    and saved.get("limit") is None):
                model.load_state_dict(saved["state_dict"])
                opt.load_state_dict(saved["opt"])
                sched.load_state_dict(saved["sched"])
                start_ep = saved["epoch"] + 1
                best_acc = saved["best_acc"]
                print(f"resuming from epoch {start_ep} of {args.epochs} "
                      f"(best val acc so far {best_acc:.4f})", flush=True)
            else:
                print("ignoring stale resume file (settings changed)",
                      flush=True)
                resume_path.unlink()
        except Exception as e:  # corrupt resume file: start fresh
            print(f"ignoring unreadable resume file ({e})", flush=True)
            resume_path.unlink(missing_ok=True)
    t_start = time.time()
    for ep in range(start_ep, args.epochs):
        t0 = time.time()
        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        # Step 9: one training epoch.
        #   Each batch is (image, metadata vector, label). The forward
        #   pass runs in bfloat16 (fast on this CPU; weights stay fp32),
        #   then the loss is back-propagated and the optimiser steps.
        for x, m, y, _ in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(x, m)
                loss = criterion(out, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        sched.step()
        # Step 10: validate after each epoch.
        #   The validation set is never trained on, so val accuracy is the
        #   honest signal for which checkpoint is best.
        model.eval()
        v_correct, v_n = 0, 0
        with torch.no_grad():
            for x, m, y, _ in val_loader:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = model(x.to(device), m.to(device))
                v_correct += (out.argmax(1) == y.to(device)).sum().item()
                v_n += len(y)
        val_acc = v_correct / max(v_n, 1)
        rec = {"epoch": ep, "train_loss": round(tot_loss / n, 4),
               "train_acc": round(correct / n, 4),
               "val_acc": round(val_acc, 4),
               "minutes": round((time.time() - t0) / 60, 2)}
        # Step 11: append the epoch record to the history file immediately
        #   (so a crash loses at most the current epoch) and print it.
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  epoch {ep} loss={rec['train_loss']:.4f} "
              f"train_acc={rec['train_acc']:.4f} val_acc={val_acc:.4f} "
              f"({rec['minutes']} min)", flush=True)
        # Step 12: keep the best checkpoint.
        #   Save only when validation accuracy improves. The saved file
        #   also stores the fitted metadata encoder, so evaluation later
        #   uses the exact same encoding — no re-fitting, no mismatch.
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(),
                        "encoder": encoder.to_dict(),
                        "unfreeze": args.unfreeze},
                       best_path)
            print(f"    new best val acc {best_acc:.4f} -> {best_path}",
                  flush=True)
        # Step 12b: save resume state after every epoch (see Step 8b).
        #   A reboot now loses at most the epoch in progress.
        if args.limit is None:
            torch.save({"epoch": ep, "state_dict": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "best_acc": best_acc, "epochs": args.epochs,
                        "unfreeze": args.unfreeze, "limit": None},
                       resume_path)
    # Training finished: the resume file must go, so a later fresh run
    # does not pick up a finished run's state.
    resume_path.unlink(missing_ok=True)
    print(f"training done in {(time.time() - t_start) / 60:.1f} min, "
          f"best val acc {best_acc:.4f}")
    return best_path


@torch.no_grad()
def evaluate_hybrid(args):
    """Evaluate a trained hybrid checkpoint on the held-out test set."""
    device = torch.device("cpu")
    torch.set_num_threads(2)
    ckpt_path = Path(args.checkpoint)
    # Step 13: a checkpoint must exist before evaluation can run.
    if not ckpt_path.exists():
        print(f"No hybrid checkpoint at {ckpt_path}. Train one first:\n"
              "  ../venv/bin/python hybrid_model.py --mode train")
        return None
    saved = torch.load(ckpt_path, map_location=device)
    # Step 14: rebuild the metadata encoder from the checkpoint.
    #   The encoder was saved alongside the weights at training time, so
    #   evaluation encodes age/sex/site exactly as training did. A plain
    #   state dict (from an older run, without the encoder) falls back to
    #   re-fitting on the training split.
    if isinstance(saved, dict) and "encoder" in saved:
        encoder = MetadataEncoder.from_dict(saved["encoder"])
        state = saved["state_dict"]
    else:  # plain state dict (e.g. from an older run): refit the encoder
        encoder = MetadataEncoder().fit(load_split("train"))
        state = saved
    backbone, feat_dim = load_backbone("resnet18", args.backbone_checkpoint,
                                       device)
    model = HybridNet(backbone, feat_dim, encoder.dim(),
                      freeze_backbone=True).to(device)
    model.load_state_dict(state)
    model.eval()

    # Step 15: run the model over the test set (never used in training
    #   or checkpoint selection) and collect true vs predicted labels.
    test_df = load_split("test")
    if args.limit:
        test_df = test_df.head(args.limit)
        print(f"smoke run: evaluating on {len(test_df)} test images")
    loader = DataLoader(HybridDataset(test_df, encoder, size=224),
                        batch_size=args.batch, num_workers=0)
    truths, preds = [], []
    for x, m, y, _ in loader:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(x.to(device), m.to(device))
        preds.extend(out.argmax(1).cpu().tolist())
        truths.extend(y.tolist())
    truths = np.array(truths)
    preds = np.array(preds)
    acc = float((truths == preds).mean())
    report = classification_report(truths, preds, labels=list(range(7)),
                                   target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(truths, preds, labels=list(range(7)))
    # Step 16: write the full evaluation (accuracy, per-class
    #   precision/recall/F1, confusion matrix) to hybrid_eval.json (or
    #   hybrid_unfreeze_eval.json for the --unfreeze run — see Step 8a)
    #   and print the per-class table.
    result = {
        "model": "hybrid_resnet18+metadata",
        "backbone_checkpoint": str(args.backbone_checkpoint),
        "test_accuracy": round(acc, 4),
        "test_samples": int(len(truths)),
        "per_class": {
            c: {"precision": round(report[c]["precision"], 4),
                "recall": round(report[c]["recall"], 4),
                "f1": round(report[c]["f1-score"], 4),
                "support": int(report[c]["support"])}
            for c in CLASSES
        },
        "macro_avg_f1": round(report["macro avg"]["f1-score"], 4),
        "weighted_avg_f1": round(report["weighted avg"]["f1-score"], 4),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": CLASSES,
    }
    out_path = OUT / (f"hybrid{'_unfreeze' if args.unfreeze else ''}"
                       f"_eval.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"HYBRID TEST ACCURACY {acc:.4f} on {len(truths)} images")
    for c in CLASSES:
        pc = result["per_class"][c]
        print(f"  {c:6s} precision {pc['precision']:.3f} "
              f"recall {pc['recall']:.3f} f1 {pc['f1']:.3f} "
              f"(n={pc['support']})")
    print(f"results written to {out_path}")
    return result


def main():
    """Parse options, then train and/or evaluate the hybrid model."""
    # Step 17: command-line options.
    #   --mode: train only, eval only, or both (default).
    #   --checkpoint: the Phase 1 ResNet-18 checkpoint (image branch).
    #   --epochs / --batch: training length and batch size.
    #   --limit N: smoke test on N images only.
    #   --unfreeze: also train ResNet layer4 at a low learning rate.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="both",
                    choices=["train", "eval", "both"],
                    help="train, evaluate, or both (default)")
    ap.add_argument("--checkpoint",
                    default=str(default_checkpoint("resnet18")),
                    help="Phase 1 ResNet-18 checkpoint (image branch)")
    ap.add_argument("--backbone-checkpoint",
                    default=str(default_checkpoint("resnet18")),
                    help="Backbone checkpoint used when evaluating")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None,
                    help="use only N images (smoke test)")
    ap.add_argument("--unfreeze", action="store_true",
                    help="also train ResNet layer4 at a low learning rate")
    args = ap.parse_args()

    best_path = None
    if args.mode in ("train", "both"):
        best_path = train_hybrid(args)
    if args.mode in ("eval", "both"):
        # After training, evaluate the checkpoint that was just saved
        # (frozen or unfreeze — train_hybrid returns its own path).
        # In eval-only mode the --checkpoint argument is used as given.
        if best_path is not None:
            args.checkpoint = str(best_path)
        evaluate_hybrid(args)


if __name__ == "__main__":
    main()
