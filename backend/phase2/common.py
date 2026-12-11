"""Shared helpers for Phase 2 of the MSc skin-lesion rebuild.

Phase 2 adds the novelty work on top of the four base image-only models:
a hybrid image + metadata classifier, Grad-CAM explainability, fairness
breakdowns and confidence / uncertainty checks.

Everything here is read-only with respect to the running training job:
it reads the split CSVs, the finished checkpoints and the results files
under ~/workspace/msc-rebuild/, and writes only into phase2/outputs/.

Conventions (same as train.py in the parent folder):
- 7 classes, in this order: akiec, bcc, bkl, df, mel, nv, vasc.
- Images are 224x224, ImageNet mean/std normalisation.
- Checkpoints are plain PyTorch state dicts of the model built by
  train.py's build_model() (ResNet with a 7-class final layer).
- A "predictions file" is a JSON document with this shape:
      {"model": "resnet18", "split": "test", "n": 1019,
       "samples": [{"image_id": "ISIC_xxxxxxx", "true": "nv",
                    "pred": "mel", "probs": [0.01, ..., 0.9]}, ...]}
  It is the per-sample output the base training script does NOT write,
  so fairness / uncertainty scripts can generate it from a checkpoint
  with --generate, or you can generate it once and reuse it.
"""
# Step 1: imports.
#   pathlib/json: paths and the predictions-file JSON format.
#   numpy/pandas: the metadata vectors and the split CSVs.
#   torch/torchvision: model loading, image transforms, data loading.
#   PIL: reading the lesion images.
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Step 2: folders.
#   PHASE2 is this file's folder; ROOT is the rebuild folder above it.
#   OUT is where every Phase 2 output goes (predictions, reports,
#   Grad-CAM images) — nothing here ever writes into the training
#   folders, so Phase 2 cannot disturb a running training job.
PHASE2 = Path(__file__).resolve().parent
ROOT = PHASE2.parent                      # ~/workspace/msc-rebuild/
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "results"
OUT = PHASE2 / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "gradcam").mkdir(parents=True, exist_ok=True)

# Step 3: the 7 HAM10000 classes in the same fixed order as train.py.
#   The order must match exactly, or class indices would mean different
#   diseases in different scripts.
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES = {
    "akiec": "Actinic keratosis",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}
LABEL2IDX = {c: i for i, c in enumerate(CLASSES)}
# Step 4: ImageNet normalisation — identical to train.py, for the same
#   reason: the checkpoints were trained on images normalised this way.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Step 5: the three sex values the metadata encoder knows about. Any other
#   value (including a missing one) falls back to "unknown".
SEX_VALUES = ["female", "male", "unknown"]


# ---------------------------------------------------------------- metadata
class MetadataEncoder:
    """Turn HAM10000 metadata (age, sex, lesion site) into a fixed vector.

    - age: missing values filled with the training median, then scaled
      (age - median) / 25, clipped to [-2, 2]. A second number flags
      whether the age was missing (1 = missing, 0 = present).
    - sex: one-hot over female / male / unknown.
    - localisation: one-hot over the sites seen in the training split;
      a site never seen in training falls back to the "unknown" slot.

    Vector layout: [age_scaled, age_missing, sex(3), localisation(N)].
    With the HAM10000 training split this is 2 + 3 + 15 = 20 numbers.
    """

    def __init__(self):
        self.age_median = 45.0
        self.loc_values = []

    def fit(self, df):
        """Learn the encoding from the training split only.

        WHY fit on train only: the median age and the list of lesion
        sites must come from training data alone. Fitting on the test
        set would leak test information into the model.
        """
        self.age_median = float(df["age"].median())
        locs = sorted(str(v) for v in df["localization"].dropna().unique())
        if "unknown" not in locs:
            locs.append("unknown")
        self.loc_values = locs
        return self

    def dim(self):
        """Length of the metadata vector: 2 (age) + 3 (sex) + N (sites)."""
        return 2 + len(SEX_VALUES) + len(self.loc_values)

    def encode_row(self, row):
        """Encode one patient's metadata into a fixed-length vector."""
        vec = np.zeros(self.dim(), dtype=np.float32)
        # Age: scale around the training median so a typical age is near
        # 0 and an extreme age is near +/-2 (clipped, so one very old or
        # young patient cannot dominate). A missing age becomes the median
        # (scaled value 0) AND sets the missing flag, so the network can
        # learn that "age unknown" itself carries information.
        age = row.get("age", np.nan)
        if pd.isna(age):
            vec[0] = 0.0          # median after scaling
            vec[1] = 1.0          # age was missing
        else:
            vec[0] = float(np.clip((float(age) - self.age_median) / 25.0,
                                   -2.0, 2.0))
            vec[1] = 0.0
        # Sex: one-hot — exactly one of the three slots is 1. Unknown or
        # unexpected values fall back to the "unknown" slot.
        sex = str(row.get("sex", "unknown")).lower()
        if sex in SEX_VALUES:
            vec[2 + SEX_VALUES.index(sex)] = 1.0
        else:
            vec[2 + SEX_VALUES.index("unknown")] = 1.0
        # Lesion site: one-hot over the sites seen in training. A site
        # never seen in training (e.g. only present in the test set)
        # falls back to "unknown" instead of crashing.
        loc = str(row.get("localization", "unknown"))
        if loc not in self.loc_values:
            loc = "unknown"
        vec[5 + self.loc_values.index(loc)] = 1.0
        return vec

    def encode_df(self, df):
        """Encode every row of a split into a (n_rows, dim) array."""
        return np.stack([self.encode_row(r) for _, r in df.iterrows()])

    def to_dict(self):
        """Save the fitted encoder so a saved hybrid model can reuse it."""
        return {"age_median": self.age_median,
                "loc_values": self.loc_values}

    @classmethod
    def from_dict(cls, d):
        """Rebuild an encoder from a saved dict (no re-fitting)."""
        enc = cls()
        enc.age_median = float(d["age_median"])
        enc.loc_values = list(d["loc_values"])
        return enc


def load_split(name):
    """Load one split CSV: 'train', 'val' or 'test'."""
    return pd.read_csv(DATA / f"split_{name}.csv")


# ------------------------------------------------------------------- images
def eval_transform(size=224):
    """Transforms for validation/test: resize, tensor, normalise.

    No augmentation here — evaluation must score each image exactly as
    it is, or results would not be comparable between runs.
    """
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size=224):
    """Transforms for training: same as eval, plus augmentation.

    WHY augment: random flips, rotation up to 25 degrees and
    brightness/contrast jitter show the model slightly different versions
    of each image every epoch, which stops it memorising the small,
    imbalanced training set. Identical to train.py's training transforms
    so the hybrid model sees data the same way the base models did.
    """
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class HybridDataset(Dataset):
    """One row -> (image tensor, metadata vector, label index, image_id)."""

    def __init__(self, df, encoder, size=224, train=False):
        self.df = df.reset_index(drop=True)
        self.encoder = encoder
        self.size = size
        self.tf = train_transform(size) if train else eval_transform(size)
        # Encode all metadata once up front (fast) instead of per image.
        self.meta = encoder.encode_df(self.df)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(ROOT / row["path"]).convert("RGB")
        return (self.tf(img),
                torch.from_numpy(self.meta[i]),
                LABEL2IDX[row["dx"]],
                row["image_id"])


class ImageOnlyDataset(Dataset):
    """One row -> (image tensor, label index, image_id). No metadata."""

    def __init__(self, df, size=224, train=False):
        self.df = df.reset_index(drop=True)
        self.tf = train_transform(size) if train else eval_transform(size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(ROOT / row["path"]).convert("RGB")
        return self.tf(img), LABEL2IDX[row["dx"]], row["image_id"]


# ------------------------------------------------------------------- models
def build_classifier(model_name):
    """Build the same classifier train.py builds (7-class final layer)."""
    # NOTE: weights=None here — the weights come from the checkpoint loaded
    # in load_classifier(), not from ImageNet. The architecture must match
    # train.py's build_model() exactly or the checkpoint will not load.
    if model_name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 7)
    elif model_name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 7)
    elif model_name == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(4096, 7)
    elif model_name == "inception_v3":
        m = models.inception_v3(weights=None, aux_logits=False)
        m.fc = nn.Linear(m.fc.in_features, 7)
    else:
        raise ValueError(f"unknown model: {model_name}")
    return m


def load_classifier(model_name, checkpoint_path, device):
    """Build a classifier and load a finished checkpoint into it."""
    model = build_classifier(model_name)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_backbone(model_name, checkpoint_path, device):
    """Load a checkpoint and return (feature extractor, feature dim).

    The final classification layer is replaced by an identity, so the
    network returns the pooled feature vector (512 for ResNet-18,
    2048 for ResNet-50) instead of class scores.
    """
    # Step 6: backbone for the hybrid model.
    #   WHY strip the head: the hybrid model needs the image FEATURES
    #   (the 512 numbers that describe what the network saw), not the
    #   7 class scores. Replacing the final layer with an identity makes
    #   the network output those features, which are then fused with the
    #   metadata branch.
    model = load_classifier(model_name, checkpoint_path, device)
    if model_name.startswith("resnet") or model_name == "inception_v3":
        feat_dim = model.fc.in_features
        model.fc = nn.Identity()
    else:  # vgg16: features + avgpool, drop the classifier
        feat_dim = 4096
        model.classifier = nn.Identity()
        model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    return model, feat_dim


def default_checkpoint(model_name):
    """Path of a model's best checkpoint: checkpoints/<model>_best.pt."""
    return CKPT / f"{model_name}_best.pt"


# -------------------------------------------------------------- predictions
def generate_predictions(checkpoint_path, model_name, split="test",
                         limit=None, batch=16, out_path=None,
                         device=None):
    """Run a checkpoint over a split and save per-sample predictions.

    Writes the predictions-file JSON described at the top of this module.
    This is inference only (no training). On this CPU the full test set
    (1,019 images, ResNet-18) takes a few minutes; pass limit=N for a
    quick smoke run.
    """
    # Step 7: generate the per-sample predictions file.
    #   WHY it exists: train.py only writes aggregate metrics (accuracy,
    #   per-class F1, confusion matrix). Fairness and uncertainty need
    #   one row per image — true label, predicted label and the 7 class
    #   probabilities — so this function runs a finished checkpoint over
    #   the test set and saves exactly that.
    device = device or torch.device("cpu")
    torch.set_num_threads(2)
    model = load_classifier(model_name, checkpoint_path, device)
    size = 299 if model_name == "inception_v3" else 224
    df = load_split(split)
    if limit:
        df = df.head(limit)
    loader = DataLoader(ImageOnlyDataset(df, size), batch_size=batch,
                        num_workers=0)
    samples = []
    # Inference only: torch.no_grad() skips gradient bookkeeping, which
    # saves memory and time.
    with torch.no_grad():
        for x, y, img_ids in loader:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(x.to(device))
            if isinstance(out, tuple):
                out = out[0]
            # Softmax turns raw scores into probabilities that sum to 1;
            # the predicted class is the one with the highest probability.
            probs = torch.softmax(out.float(), dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            for j, img_id in enumerate(img_ids):
                samples.append({
                    "image_id": str(img_id),
                    "true": CLASSES[int(y[j])],
                    "pred": CLASSES[int(preds[j])],
                    "probs": [round(float(p), 4) for p in probs[j]],
                })
    doc = {"model": model_name, "split": split, "n": len(samples),
           "samples": samples}
    if out_path is None:
        out_path = OUT / f"predictions_{model_name}.json"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    acc = float(np.mean([s["true"] == s["pred"] for s in samples]))
    print(f"wrote {len(samples)} predictions to {out_path} "
          f"(accuracy {acc:.4f})")
    return doc


def load_predictions(path):
    """Load a predictions file, with a clear error if it is not one.

    The per-model results files (e.g. results/resnet18_results.json)
    only hold aggregate metrics, not per-sample predictions, so they
    cannot be used here — the error message says exactly that.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No predictions file at {path}.\n"
            "Generate one from a finished checkpoint, e.g.:\n"
            f"  venv/bin/python evaluate_fairness.py --generate "
            f"--checkpoint {CKPT}/resnet18_best.pt\n"
            "or run generate_predictions() from common.py.")
    with open(path) as f:
        doc = json.load(f)
    if "samples" not in doc:
        raise ValueError(
            f"{path} has no per-sample predictions — it looks like an "
            "aggregate results file (per-class metrics and confusion "
            "matrix only).\n"
            "This script needs a predictions file with one entry per "
            "test image (image_id, true label, predicted label and "
            "class probabilities).\n"
            "Generate one from a finished checkpoint, e.g.:\n"
            "  venv/bin/python evaluate_fairness.py --generate "
            "--checkpoint "
            f"{CKPT}/resnet18_best.pt")
    return doc


def predictions_to_df(doc, split="test"):
    """Join predictions with the split CSV metadata on image_id."""
    # Step 8: attach the patient metadata (age, sex, lesion site) to each
    #   prediction by joining on image_id. The fairness script needs the
    #   metadata to group accuracy by patient group; the uncertainty
    #   script needs the confidence (highest class probability).
    pred_df = pd.DataFrame(doc["samples"])
    meta = load_split(split)
    merged = pred_df.merge(meta, on="image_id", how="left",
                           suffixes=("", "_meta"))
    if merged["age"].isna().all() and "age" not in pred_df.columns:
        raise ValueError("could not join predictions to split metadata "
                         "(image_id mismatch?)")
    merged["correct"] = merged["true"] == merged["pred"]
    merged["confidence"] = merged["probs"].apply(max)
    return merged
