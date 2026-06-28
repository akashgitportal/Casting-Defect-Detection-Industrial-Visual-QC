import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = PROJECT_ROOT / "models" / "casting_resnet_finetuned.pth"
CLASS_NAMES = ["def_front", "ok_front"]   # index 0, 1 — must match training
DEVICE = torch.device("cpu")              # inference on CPU is fine for one image

# Same preprocessing as resnet_eval_tfms during training — must match exactly
_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Model loading — rebuild architecture, then load weights into it
# ---------------------------------------------------------------------------
def load_model():
    model = models.resnet50(weights=None)          # no pretrained download; we load our own
    model.fc = nn.Linear(model.fc.in_features, 2)  # same 2-class head as training
    state = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


model = load_model()

# Hook the last ResNet block for Grad-CAM (same target layer as the notebook)
_activations = {}
_gradients = {}

def _forward_hook(module, inp, out):
    _activations["value"] = out.detach()

def _backward_hook(module, grad_in, grad_out):
    _gradients["value"] = grad_out[0].detach()

_target_layer = model.layer4[-1]
_target_layer.register_forward_hook(_forward_hook)
_target_layer.register_full_backward_hook(_backward_hook)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(image: Image.Image):
    """Returns (label, confidence, defect_probability)."""
    x = _transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]
    pred_idx = int(probs.argmax().item())
    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx].item(), 4),
        "defect_probability": round(probs[0].item(), 4),  # index 0 == def_front
    }


# ---------------------------------------------------------------------------
# Grad-CAM — returns a heatmap overlay as PNG bytes
# ---------------------------------------------------------------------------
def generate_gradcam_overlay(image: Image.Image, target_class: int = 0):
    """Returns PNG bytes of the original image with a defect-evidence heatmap overlaid.
    target_class defaults to 0 (def_front) so the heatmap always explains defect evidence."""
    x = _transform(image).unsqueeze(0).to(DEVICE)

    # forward + backward to fire the hooks (no no_grad here — we need gradients)
    logits = model(x)
    model.zero_grad()
    logits[0, target_class].backward()

    acts = _activations["value"]            # [1, 2048, 7, 7]
    grads = _gradients["value"]             # [1, 2048, 7, 7]
    weights = grads.mean(dim=[2, 3], keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # build the overlay with matplotlib (no GUI backend needed)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = image.convert("L").resize((224, 224))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(base, cmap="gray")
    ax.imshow(cam, cmap="jet", alpha=0.5)
    ax.axis("off")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()