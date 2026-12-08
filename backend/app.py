"""Side-by-side skin-lesion checker — small Flask web app (CPU, PyTorch).

Upload a lesion photo and the page shows, side by side:
  LEFT:  the original photo.
  RIGHT: the Grad-CAM heatmap — where the ResNet-50 model was looking —
         with the prediction, confidence and all 7 class probabilities.
Below that, a MODEL COMPARISON row shows the same photo's top
prediction from all four models — ResNet-50, ResNet-18, VGG16 and
InceptionV3 — side by side, and the JSON API (POST /api/predict) also
returns the hybrid image+patient-data prediction when age, sex and
lesion site are supplied.

Everything here is REAL inference from the trained checkpoints — nothing
is simulated or made up. If a checkpoint file is missing from
backend/checkpoints/, that model is skipped with a warning.

How to run (from this folder — see backend/README.md for setup):
    python app.py
Then open http://127.0.0.1:5000 in a browser.

IMPORTANT — what this is NOT:
  A research demo, NOT a medical diagnosis. The models were trained on
  dermatoscopic (clinic close-up) photos, not phone photos, and even
  the best model is right ~85% of the time, so it is wrong about
  1 time in 7. Never use its output as medical advice.
"""

# Step 1: imports.
#   base64/io: turn images into text so they can be embedded in the page
#   (no separate image files to serve).
#   flask: the tiny web framework (installed in the project venv).
#   matplotlib (Agg: no display needed) + numpy: the Grad-CAM overlay.
#   PIL: reading the uploaded photo. torch/torchvision: the models.
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

# Step 2: where this backend lives, so the app works from any folder.
#   HERE is this backend folder. It is self-contained: the trained
#   checkpoints go in backend/checkpoints/ and the hybrid model code +
#   checkpoint in backend/phase2/ (see backend/README.md).
HERE = Path(__file__).resolve().parent
ROOT = HERE

# Step 3: the 7 HAM10000 classes, in alphabetical order.
#   WHY fixed order: the class index (0-6) is the model's output
#   position, so this order must match train.py exactly, or the names
#   shown on the page would be wrong.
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
# Step 4: ImageNet normalisation — identical to train.py and predict.py.
#   WHY: the checkpoints were trained on images normalised this way.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Step 5: which models the app uses, and their saved checkpoints.
#   "size": the square input size the model expects (224x224 for the
#   three ResNet/VGG models; InceptionV3 takes 299x299).
#   "main": ResNet-50 is the main model (best image-only model, 84.6%
#   test accuracy), so it is the one the Grad-CAM heatmap is drawn for.
#   InceptionV3 was added 8 Dec 2026 after it finished training (73.2%).
MODELS = {
    "resnet50": {"size": 224, "label": "ResNet-50",
                 "checkpoint": ROOT / "checkpoints" / "resnet50_best.pt",
                 "main": True},
    "resnet18": {"size": 224, "label": "ResNet-18",
                 "checkpoint": ROOT / "checkpoints" / "resnet18_best.pt",
                 "main": False},
    "vgg16": {"size": 224, "label": "VGG16",
              "checkpoint": ROOT / "checkpoints" / "vgg16_best.pt",
              "main": False},
    "inception_v3": {"size": 299, "label": "InceptionV3",
                     "checkpoint": ROOT / "checkpoints" / "inception_v3_best.pt",
                     "main": False},
}

# Step 6: keep CPU use low — Phase 2 (hybrid training) may still be
# running on this machine, and checking one photo does not need many
# threads.
torch.set_num_threads(2)
DEVICE = torch.device("cpu")

app = Flask(__name__)
# Step 7: uploads are photos only, and small (a lesion photo does not
# need to be bigger than 10 MB).
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# Step 7b: the hybrid model (image + patient data) — Phase 2.
#   Paths point at the hybrid checkpoint and its evaluation file.
#   The LIVE hybrid is the layer4-unfrozen run (test 85.9%, best val
#   86.8%) — the best model of the rebuild. The frozen run's files
#   (hybrid_best.pt / hybrid_eval.json, test 84.9%) stay on disk as a
#   fallback but are no longer served.
#   The hybrid is loaded lazily (see load_hybrid) because it is only
#   needed when a photo comes with patient information.
HYBRID_CKPT = ROOT / "phase2" / "outputs" / "hybrid_unfreeze_best.pt"
HYBRID_EVAL = ROOT / "phase2" / "outputs" / "hybrid_unfreeze_eval.json"
# Measured test accuracies in percent (n = 1,002 test images) for the
# API comparison. These are real results from the rebuild — never edit
# them to a target number.
TEST_ACCURACY = {
    "resnet50": 84.6,
    "resnet18": 83.2,
    "vgg16": 75.0,
    "inception_v3": 73.2,
}
DISCLAIMER = "Demo / research only — not a medical diagnosis."


def build_model(name):
    """Build the same architecture train.py trained, with no weights yet.

    weights=None on purpose: we do NOT download ImageNet weights here,
    because the next step overwrites every weight with our trained
    checkpoint. (Same code as predict.py — kept in sync on purpose.)
    """
    if name == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 7)
    elif name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 7)
    elif name == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(4096, 7)
    elif name == "inception_v3":
        # aux_logits=True matches train.py; in eval mode the model
        # returns only the main prediction, so the extra head is ignored.
        # Input size is 299x299 (see MODELS), not 224 like the others.
        m = models.inception_v3(weights=None, aux_logits=True)
        m.fc = nn.Linear(m.fc.in_features, 7)
    else:
        raise ValueError(f"unknown model: {name}")
    return m


def load_all_models():
    """Load every finished checkpoint once, at startup.

    READ-ONLY: checkpoints are only ever read (torch.load), never
    written, so loading them cannot disturb the training that may
    still be running on this machine.
    """
    loaded = {}
    for name, cfg in MODELS.items():
        if not cfg["checkpoint"].exists():
            print(f"WARNING: no checkpoint at {cfg['checkpoint']} — "
                  f"{cfg['label']} will be skipped.")
            continue
        model = build_model(name)
        model.load_state_dict(torch.load(cfg["checkpoint"],
                                        map_location=DEVICE))
        model.eval()  # eval mode: no dropout, fixed batch-norm.
        loaded[name] = model
        print(f"loaded {cfg['label']} from {cfg['checkpoint'].name}")
    return loaded


# Step 8: load the models once when the app starts, not once per photo
# (loading takes seconds; a photo check takes under a second).
MODELS_LOADED = load_all_models()
if "resnet50" not in MODELS_LOADED:
    print("ERROR: ResNet-50 (the main model) could not be loaded. "
          "Wait until it finishes training.")
    sys.exit(1)


def preprocess(pil_image, size):
    """Prepare one photo exactly as the test photos were prepared.

    No augmentation (no flips/rotation): a new photo must be scored
    exactly as it is, or the result would not be comparable with the
    reported test accuracy. (Same transforms as train.py's test path.)
    """
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return tf(pil_image.convert("RGB"))


def predict_probs(model, img_tensor):
    """Run one prepared photo through one model, return 7 probabilities."""
    with torch.no_grad():  # no gradients needed for a prediction.
        logits = model(img_tensor.unsqueeze(0).to(DEVICE))
    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.softmax(logits, dim=1)[0].tolist()


# Step 11b: the hybrid model (image + patient data).
#   WHY lazy: the hybrid checkpoint is 45 MB and is only needed when a
#   request includes age/sex/site, so it is loaded once on first use
#   and then kept in memory. The model code is imported from phase2/
#   (the same HybridNet / MetadataEncoder predict.py uses) instead of
#   being copied here, so there is only one copy of the hybrid logic.
_HYBRID = {"model": None, "encoder": None}


def hybrid_is_trained():
    """True only if the hybrid model was trained on the FULL data.

    WHY this check matters: a smoke-test checkpoint already exists in
    phase2/outputs/ from 7 Dec 2026 (1 epoch, 160 images, tested on
    only 48 images). Using it for real predictions would be misleading,
    so the hybrid path is allowed only when its evaluation file shows
    it was tested on at least 500 test images. (Same guard as
    predict.py — kept in sync on purpose.)
    """
    if not HYBRID_CKPT.exists() or not HYBRID_EVAL.exists():
        return False
    try:
        return json.loads(HYBRID_EVAL.read_text()).get("test_samples", 0) >= 500
    except Exception:
        return False


def hybrid_test_accuracy():
    """Measured test accuracy (%) of the trained hybrid model, or None."""
    try:
        return round(
            json.loads(HYBRID_EVAL.read_text())["test_accuracy"] * 100, 1)
    except Exception:
        return None


def load_hybrid():
    """Load the hybrid model once; return (model, encoder) or (None, None).

    Any failure (checkpoint missing, file being rewritten by the still
    running Phase 2 training, unreadable file) returns None instead of
    crashing the request — the API then reports the hybrid as
    unavailable and still returns the image-only results. A failed load
    is NOT cached, so a later request retries (e.g. after Phase 2
    finishes writing a new checkpoint).
    """
    if _HYBRID["model"] is not None:
        return _HYBRID["model"], _HYBRID["encoder"]
    if not hybrid_is_trained():
        return None, None
    try:
        phase2_dir = str(ROOT / "phase2")
        if phase2_dir not in sys.path:
            sys.path.insert(0, phase2_dir)
        from common import MetadataEncoder  # noqa: E402
        from hybrid_model import HybridNet, load_backbone  # noqa: E402
        saved = torch.load(HYBRID_CKPT, map_location=DEVICE)
        encoder = MetadataEncoder.from_dict(saved["encoder"])
        backbone, feat_dim = load_backbone(
            "resnet18", ROOT / "checkpoints" / "resnet18_best.pt", DEVICE)
        # Build the model to match the checkpoint: it records whether
        # layer4 was unfrozen during training ("unfreeze": True for the
        # live unfreeze run). For inference this only affects
        # requires_grad, but matching it keeps the build honest.
        model = HybridNet(backbone, feat_dim, encoder.dim(),
                          freeze_backbone=not saved.get("unfreeze", False)).to(DEVICE)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        _HYBRID["model"] = model
        _HYBRID["encoder"] = encoder
        print(f"loaded hybrid model from {HYBRID_CKPT.name}")
    except Exception as e:  # noqa: BLE001 — any load failure = unavailable
        print(f"WARNING: hybrid model could not be loaded ({e})")
    return _HYBRID["model"], _HYBRID["encoder"]


def predict_hybrid(pil_image, age, sex, site):
    """Run one photo + patient data through the hybrid model.

    Returns the list of 7 probabilities, or None if the hybrid model
    is not available. The photo is prepared at 224x224, exactly as in
    training; the patient data is encoded with the encoder saved in the
    checkpoint, so it matches training exactly.
    """
    model, encoder = load_hybrid()
    if model is None:
        return None
    row = {"age": age, "sex": sex or "unknown",
           "localization": site or "unknown"}
    meta = torch.tensor(encoder.encode_row(row),
                        dtype=torch.float32).unsqueeze(0)
    tensor = preprocess(pil_image, 224)
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(DEVICE), meta.to(DEVICE))
    return torch.softmax(logits, dim=1)[0].tolist()


def gradcam_heatmap(model, name, img_tensor):
    """Grad-CAM: where the model was looking, as a 0-1 heatmap array.

    Adapted from phase2/gradcam.py (same hooks, same maths): forward
    hooks capture the last conv layer's activations, a backward hook
    captures the gradient of the predicted class score, and the heatmap
    is the activations weighted by those per-channel gradients, keeping
    only positive contributions (ReLU) and scaling to 0-1.
    """
    # Step 9: pick the last convolutional layer — it holds the most
    # abstract spatial features while still keeping a spatial map, so
    # the heatmap can be overlaid on the photo.
    if name.startswith("resnet"):
        layer = model.layer4[-1]
    else:  # vgg16
        layer = model.features[28]
    acts, grads = [], []

    def fwd_hook(_, __, out):
        acts.append(out.detach())

    def bwd_hook(_, gin, __):
        grads.append(gin[0].detach())

    h1 = layer.register_forward_hook(fwd_hook)
    h2 = layer.register_full_backward_hook(bwd_hook)
    x = img_tensor.unsqueeze(0).to(DEVICE).requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x)
    if isinstance(out, tuple):
        out = out[0]
    cls = out.argmax(1).item()
    model.zero_grad()
    out[0, cls].backward()
    h1.remove()
    h2.remove()
    weights = grads[0][0].float().mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * acts[0][0].float()).sum(0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cls, cam.cpu().numpy()


def image_to_data_uri(pil_image):
    """Encode a PIL image as a base64 data URI for embedding in HTML."""
    buf = io.BytesIO()
    pil_image.convert("RGB").save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(
        buf.getvalue()).decode()


def make_overlay_uri(pil_image, cam, size=224):
    """Blend the Grad-CAM heatmap over the photo (55% photo, 45% heat).

    Same blend as phase2/gradcam.py, so the heatmap means the same
    thing here as in the paper figures.
    """
    orig = np.array(pil_image.convert("RGB").resize((size, size)),
                    dtype=np.float32) / 255.0
    cam_img = np.array(Image.fromarray((cam * 255).astype(np.uint8))
                       .resize((size, size)), dtype=np.float32) / 255.0
    heat = plt.cm.jet(cam_img)[:, :, :3]
    overlay = np.clip(0.55 * orig + 0.45 * heat, 0, 1)
    return image_to_data_uri(Image.fromarray((overlay * 255).astype(np.uint8)))


def analyse_photo(pil):
    """Run one photo through the image-only models + Grad-CAM.

    Shared by the HTML page and the JSON API so both show the same
    numbers. Returns the dict the page template expects: original +
    overlay data URIs, main prediction, the 7 class probabilities
    (highest first) and the 4-model comparison. The API reuses this
    dict and adds the hybrid result on top.
    """
    # Step 11: the main model (ResNet-50) predicts + Grad-CAM.
    main_name = "resnet50"
    main = MODELS_LOADED[main_name]
    tensor = preprocess(pil, MODELS[main_name]["size"])
    probs = predict_probs(main, tensor)
    cls, cam = gradcam_heatmap(main, main_name, tensor)
    # Step 12: the other finished models predict the same photo
    # (no Grad-CAM for them — just their top answer).
    comparison = []
    for name, cfg in MODELS.items():
        p = probs if name == main_name else predict_probs(
            MODELS_LOADED[name],
            preprocess(pil, cfg["size"]))
        top = max(range(7), key=lambda i: p[i])
        comparison.append({
            "label": cfg["label"],
            "pred": CLASS_NAMES[CLASSES[top]],
            "code": CLASSES[top],
            "conf": p[top] * 100,
            "is_main": name == main_name,
        })
    # Step 13: package everything the page needs. Images are
    # embedded as data URIs, so no files are written to disk.
    ranked = sorted(range(7), key=lambda i: probs[i], reverse=True)
    return {
        "orig_uri": image_to_data_uri(
            pil.resize((448, 448))),
        "overlay_uri": make_overlay_uri(pil, cam),
        "pred": CLASS_NAMES[CLASSES[cls]],
        "code": CLASSES[cls],
        "conf": probs[cls] * 100,
        "probs": [{"name": CLASS_NAMES[CLASSES[i]],
                   "code": CLASSES[i],
                   "pct": probs[i] * 100} for i in ranked],
        "comparison": comparison,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    """Home page: upload form on GET, results on POST."""
    result = None
    error = None
    if request.method == "POST":
        # Step 10: read the uploaded file and check it is a photo.
        f = request.files.get("photo")
        if not f or not f.filename:
            error = "Please choose a photo first."
        else:
            ext = f.filename.rsplit(".", 1)[-1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                error = "Please upload a JPG or PNG photo."
        if error is None:
            try:
                pil = Image.open(f.stream).convert("RGB")
            except Exception:
                error = "That file could not be read as a photo."
        if error is None:
            # Step 14: the shared analysis (main prediction, Grad-CAM,
            # 4-model comparison) — same numbers the API returns.
            result = analyse_photo(pil)
    return render_template("index.html", result=result, error=error)


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def api_predict():
    """JSON API for the Next.js frontend: POST a photo, get predictions.

    Multipart form fields:
      photo   (required) the lesion photo, JPG or PNG.
      age     (optional) patient age in years, e.g. 55.
      sex     (optional) "female" or "male".
      site    (optional) lesion site, e.g. "abdomen", "back", "face".

    Response JSON:
      main          the ResNet-50 prediction {model, label, code, confidence}.
      probabilities the 7 class probabilities for ResNet-50, highest first.
      comparison    the 4 image-only models, each with its measured test
                    accuracy (real rebuild results, n = 1,002).
      original_uri  the uploaded photo as a data URI.
      overlay_uri   the Grad-CAM heatmap overlay as a data URI.
      hybrid        the hybrid (image + patient data) prediction, or null.
      hybrid_note   why the hybrid result is missing, when it is.
      disclaimer    "Demo / research only — not a medical diagnosis."

    The hybrid result needs all three patient fields AND a fully trained
    hybrid model (see hybrid_is_trained). Without patient info the
    hybrid is null with a note — the image-only results are still
    returned. A request with no photo gets HTTP 400 with {"error": ...}.
    """
    if request.method == "OPTIONS":
        # Step 15: CORS preflight — the browser asks first whether the
        # frontend (port 3000) may call this API (port 5000).
        return "", 204
    # Step 16: the photo is required; everything else is optional.
    f = request.files.get("photo")
    if not f or not f.filename:
        return jsonify({"error": "No photo supplied — upload a JPG or "
                                 "PNG photo."}), 400
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Please upload a JPG or PNG photo."}), 400
    try:
        pil = Image.open(f.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "That file could not be read as a "
                                 "photo."}), 400
    # Step 17: optional patient info. Bad values are treated as missing
    # rather than failing the whole request — the image-only results
    # are still useful on their own.
    age = None
    raw_age = (request.form.get("age") or "").strip()
    if raw_age:
        try:
            age = float(raw_age)
            if not 0 <= age <= 120:
                age = None
        except ValueError:
            age = None
    sex = (request.form.get("sex") or "").strip().lower()
    if sex not in ("female", "male"):
        sex = None
    site = (request.form.get("site") or "").strip().lower() or None
    # Step 18: the shared analysis — same numbers as the HTML page.
    result = analyse_photo(pil)
    top = result["probs"][0]
    payload = {
        "main": {
            "model": "ResNet-50",
            "label": result["pred"],
            "code": result["code"],
            "confidence": round(result["conf"], 1),
        },
        "probabilities": [
            {"name": p["name"], "code": p["code"],
             "pct": round(p["pct"], 1)} for p in result["probs"]
        ],
        "comparison": [
            {"model": MODELS[name]["label"],
             "label": c["pred"],
             "code": c["code"],
             "confidence": round(c["conf"], 1),
             "test_accuracy": TEST_ACCURACY[name]}
            for name, c in zip(MODELS, result["comparison"])
        ],
        "original_uri": result["orig_uri"],
        "overlay_uri": result["overlay_uri"],
        "disclaimer": DISCLAIMER,
    }
    # Step 19: the hybrid result — only when all three patient fields
    # were supplied. Anything else leaves hybrid null with a note.
    hybrid = None
    hybrid_note = None
    if age is None or sex is None or site is None:
        hybrid_note = ("Add age, sex and lesion site to get the hybrid "
                       "result (image + patient information).")
    else:
        hprobs = predict_hybrid(pil, age, sex, site)
        if hprobs is None:
            hybrid_note = ("The hybrid model is not available yet — "
                           "it is still training.")
        else:
            htop = max(range(7), key=lambda i: hprobs[i])
            hybrid = {
                "model": "Hybrid (image + age/sex/site)",
                "label": CLASS_NAMES[CLASSES[htop]],
                "code": CLASSES[htop],
                "confidence": round(hprobs[htop] * 100, 1),
                "test_accuracy": hybrid_test_accuracy(),
                "note": ("Measured test accuracy "
                         f"{hybrid_test_accuracy()}% on 1,002 images."),
            }
    payload["hybrid"] = hybrid
    payload["hybrid_note"] = hybrid_note
    return jsonify(payload)


@app.after_request
def add_cors_headers(response):
    """Let the Next.js frontend (another port) call this API.

    WHY: browsers block cross-origin requests by default. This is a
    local demo API, so any origin may call it; only the predict
    endpoint is meant to be called from another page.
    """
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


if __name__ == "__main__":
    print("Side-by-side app running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
