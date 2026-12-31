from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class ResNet50GradCAM:
    """Grad-CAM visual explainer on ResNet50 layer4[-1]."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = []

        target_layer = self.model.layer4[-1]
        self._handles.append(
            target_layer.register_forward_hook(self._save_activation)
        )
        self._handles.append(
            target_layer.register_full_backward_hook(self._save_gradient)
        )

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Compute normalized Grad-CAM heatmap in [0, 1] with shape (H, W).
        """
        self.model.eval()
        self.model.zero_grad()

        out = self.model(input_tensor)
        logits = out["logits"]
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[0, target_class]
        score.backward(retain_graph=False)

        grads = self.gradients[0]  # (C, h, w)
        acts = self.activations[0]  # (C, h, w)
        weights = torch.mean(grads, dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.sum(weights * acts, dim=0)  # (h, w)
        cam = F.relu(cam)
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, target_class


def overlay_gradcam_and_locate(
    orig_pil: Image.Image,
    cam_lowres: np.ndarray,
    hot_threshold: float = 0.55,
) -> Dict:
    """
    Upsample Grad-CAM heatmap onto original image, compute overlay, bounding box,
    quadrant localization string, and percentage of leaf region highlighted.
    """
    orig_rgb = np.array(orig_pil.convert("RGB"))
    H, W = orig_rgb.shape[:2]

    cam_resized = cv2.resize(cam_lowres, (W, H), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.58 * orig_rgb + 0.42 * heatmap_rgb)

    mask = cam_resized >= hot_threshold
    area_pct = float(100.0 * mask.mean())
    if mask.sum() == 0:
        # Fallback to peak location
        cy, cx = np.unravel_index(np.argmax(cam_resized), cam_resized.shape)
        bbox = [int(max(0, cx - W // 8)), int(max(0, cy - H // 8)), int(min(W, cx + W // 8)), int(min(H, cy + H // 8))]
    else:
        ys, xs = np.where(mask)
        cy, cx = float(ys.mean()), float(xs.mean())
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    v_pos = "Upper" if cy < H / 3 else ("Lower" if cy > 2 * H / 3 else "Central")
    h_pos = "Left" if cx < W / 3 else ("Right" if cx > 2 * W / 3 else "Center")
    region_desc = "Central Lamina" if (v_pos == "Central" and h_pos == "Center") else f"{v_pos}-{h_pos} Region"

    # Draw subtle bounding box on overlay
    overlay_boxed = overlay.copy()
    cv2.rectangle(overlay_boxed, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 255, 255), 2)

    return {
        "overlay_image": Image.fromarray(overlay_boxed),
        "heatmap_image": Image.fromarray(heatmap_rgb),
        "bbox_xyxy": bbox,
        "region_summary": f"{region_desc} ({area_pct:.1f}% high-attention area)",
        "attention_area_pct": round(area_pct, 2),
    }


def generate_expert_recommendation(
    predicted_label: str,
    is_unknown: bool,
    confidence: float,
    entropy: float,
    attention_area_pct: float,
) -> Dict:
    """
    Generate structured agricultural recommendation & expert verification flag (Step 8).
    """
    if is_unknown:
        return {
            "expert_verification_required": True,
            "urgency": "HIGH",
            "action_title": "Unknown / Unfamiliar Leaf Condition Detected",
            "recommendation": (
                "Open-set rejection triggered: lesion pattern deviates from known classes "
                "(Healthy, Pestalotiopsis, Sigatoka). Isolate affected plant if spreading, "
                "capture whole-leaf & stem photos, and escalate to a plant pathologist for lab/field diagnosis."
            ),
        }

    if confidence < 0.70 or entropy > 0.65:
        return {
            "expert_verification_required": True,
            "urgency": "MEDIUM",
            "action_title": f"Low-Confidence Prediction ({predicted_label})",
            "recommendation": (
                f"Model tentatively suggests {predicted_label} ({confidence*100:.1f}% confidence, "
                f"elevated uncertainty). Verify under uniform daylight and request agronomist review before spraying."
            ),
        }

    if predicted_label == "Healthy":
        return {
            "expert_verification_required": False,
            "urgency": "LOW",
            "action_title": "Healthy Banana Leaf Confirmed",
            "recommendation": (
                "No known fungal disease signature detected. Maintain routine field scouting, "
                "balanced irrigation, and sanitation practices."
            ),
        }

    if predicted_label == "Sigatoka":
        return {
            "expert_verification_required": attention_area_pct > 22.0,
            "urgency": "HIGH" if attention_area_pct > 22.0 else "MEDIUM",
            "action_title": "Sigatoka Leaf Spot Detected",
            "recommendation": (
                "Remove severely necrotic lower leaves to reduce inoculum, improve canopy airflow/drainage, "
                "and consult local agricultural extension guidelines for targeted protectant/systemic fungicide rotation."
            ),
        }

    # Pestalotiopsis or other known disease
    return {
        "expert_verification_required": attention_area_pct > 25.0,
        "urgency": "MEDIUM",
        "action_title": f"{predicted_label} Leaf Spot Detected",
        "recommendation": (
            "Prune infected leaf margins, avoid overhead irrigation splash, monitor neighboring mats, "
            "and confirm severity with a field agronomist if lesion coverage exceeds 25%."
        ),
    }

