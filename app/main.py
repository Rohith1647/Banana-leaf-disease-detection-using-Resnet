import base64
import io
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.calibration import predictive_entropy, softmax
from src.config import CHECKPOINTS_DIR, HISTORY_PATH, PROJECT_ROOT, RESULTS_DIR, SPLITS_DIR
from src.dataset import get_transforms
from src.gradcam import ResNet50GradCAM, generate_expert_recommendation, overlay_gradcam_and_locate
from src.models import ResNet50OpenSetModel
from src.open_set import (
    MahalanobisDetector,
    OpenMaxDetector,
    PrototypeDetector,
    energy_score_unknown,
    msp_score_unknown,
)

STATIC_DIR = PROJECT_ROOT / "app" / "static"

app = FastAPI(title="AgriVision AI — Open-Set Banana Leaf Disease Recognition")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AgriVisionEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_transforms(is_train=False)
        self.model = None
        self.gradcam = None
        self.artifacts = None
        self.openmax = None
        self.mahalanobis = None
        self.prototype = None
        self.loaded = False

    def load(self):
        ckpt_path = CHECKPOINTS_DIR / "best_resnet50_openset.pt"
        art_path = CHECKPOINTS_DIR / "osr_artifacts.json"
        if not ckpt_path.exists() or not art_path.exists():
            raise RuntimeError("Trained checkpoints not found. Run src/train_and_eval.py first.")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        with open(art_path, "r", encoding="utf-8") as f:
            self.artifacts = json.load(f)

        self.model = ResNet50OpenSetModel(
            num_classes=ckpt["num_classes"], pretrained=False
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.gradcam = ResNet50GradCAM(self.model)
        self.openmax = OpenMaxDetector.from_state_dict(self.artifacts["openmax"])
        self.mahalanobis = MahalanobisDetector.from_state_dict(self.artifacts["mahalanobis"])
        self.prototype = PrototypeDetector.from_state_dict(self.artifacts["prototype"])
        self.loaded = True

    def predict(self, pil_img: Image.Image, osr_method: str = "OpenMax", source_label: str = "Uploaded Image"):
        if not self.loaded:
            self.load()

        t0 = time.perf_counter()
        rgb_img = pil_img.convert("RGB")
        x = self.transform(rgb_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(x)
            logits_np = out["logits"].cpu().numpy()
            feat_np = out["feat"].cpu().numpy()
            feat_norm_np = out["feat_norm"].cpu().numpy()

        # Temperature-scaled calibrated probabilities & predictive entropy
        temp = float(self.artifacts["temperature"])
        cal_probs = softmax(logits_np, temperature=temp)[0]
        entropy = float(predictive_entropy(cal_probs.reshape(1, -1))[0])
        known_classes = self.artifacts["known_classes"]
        thresholds = self.artifacts["thresholds"]

        # Evaluate all 5 OSR methods
        om_probs = self.openmax.predict_probs(logits_np)[0]
        om_pred, om_score = self.openmax.score_unknown(logits_np)
        pr_pred, pr_score = self.prototype.score_unknown(feat_norm_np)
        mh_pred, mh_score = self.mahalanobis.score_unknown(feat_np)
        en_pred, en_score = energy_score_unknown(logits_np)
        ms_pred, ms_score = msp_score_unknown(logits_np)

        method_map = {
            "OpenMax": (int(om_pred[0]), float(om_score[0]), float(thresholds["OpenMax"])),
            "Prototype": (int(pr_pred[0]), float(pr_score[0]), float(thresholds["Prototype"])),
            "Mahalanobis": (int(mh_pred[0]), float(mh_score[0]), float(thresholds["Mahalanobis"])),
            "Energy": (int(en_pred[0]), float(en_score[0]), float(thresholds["Energy"])),
            "MSP": (int(ms_pred[0]), float(ms_score[0]), float(thresholds["MSP"])),
        }
        if osr_method not in method_map:
            osr_method = "OpenMax"

        pred_idx, unk_score, thresh = method_map[osr_method]
        is_unknown = bool(unk_score >= thresh)
        if osr_method == "OpenMax":
            confidence = float(om_probs[len(known_classes)] if is_unknown else om_probs[pred_idx])
        else:
            confidence = float(cal_probs[pred_idx]) if not is_unknown else float(
                np.clip(unk_score / (abs(thresh) + 1e-6) * 0.5, 0.5, 0.99)
            )

        predicted_label = "Unknown Disease" if is_unknown else known_classes[pred_idx]

        # Grad-CAM on top known activation (shows suspicious lesion regions even for unknown diseases)
        cam_map, _ = self.gradcam.generate(x, target_class=pred_idx)
        loc_info = overlay_gradcam_and_locate(rgb_img, cam_map)
        rec = generate_expert_recommendation(
            predicted_label=predicted_label,
            is_unknown=is_unknown,
            confidence=confidence,
            entropy=entropy,
            attention_area_pct=loc_info["attention_area_pct"],
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        def _to_b64(im: Image.Image) -> str:
            buf = io.BytesIO()
            im.resize((384, 384)).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        all_method_summary = {}
        for m_name, (p_i, s_v, th_v) in method_map.items():
            m_unk = s_v >= th_v
            all_method_summary[m_name] = {
                "status": "Unknown" if m_unk else known_classes[p_i],
                "unknown_score": round(s_v, 4),
                "threshold": round(th_v, 4),
            }

        class_probs = {
            known_classes[i]: round(float(cal_probs[i]), 4) for i in range(len(known_classes))
        }
        openmax_probs = {
            **{known_classes[i]: round(float(om_probs[i]), 4) for i in range(len(known_classes))},
            "Unknown": round(float(om_probs[len(known_classes)]), 4),
        }

        result = {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_label": source_label,
            "model_mode": self.artifacts["mode"],
            "osr_method": osr_method,
            "disease_name": predicted_label,
            "known_or_unknown": "Unknown" if is_unknown else "Known",
            "is_unknown": is_unknown,
            "confidence_score": round(confidence, 4),
            "predictive_entropy": round(entropy, 4),
            "openmax_unknown_prob": round(float(om_probs[len(known_classes)]), 4),
            "disease_location": loc_info["region_summary"],
            "attention_area_pct": loc_info["attention_area_pct"],
            "bbox_xyxy": loc_info["bbox_xyxy"],
            "recommendation": rec,
            "calibrated_class_probabilities": class_probs,
            "openmax_probabilities": openmax_probs,
            "osr_method_comparison": all_method_summary,
            "inference_time_ms": latency_ms,
            "original_image_b64": _to_b64(rgb_img),
            "gradcam_overlay_b64": _to_b64(loc_info["overlay_image"]),
        }
        return result


engine = AgriVisionEngine()


def _load_history():
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _append_history(entry: dict):
    hist = _load_history()
    compact = {k: v for k, v in entry.items() if k not in {"original_image_b64", "gradcam_overlay_b64"}}
    hist.insert(0, compact)
    hist = hist[:50]
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)


@app.on_event("startup")
def startup_event():
    try:
        engine.load()
    except Exception as e:
        print("Startup warning (model load deferred):", e)


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    if not engine.loaded:
        try:
            engine.load()
        except Exception as e:
            return {"status": "not_ready", "error": str(e)}
    return {
        "status": "ready",
        "device": str(engine.device),
        "model_mode": engine.artifacts["mode"],
        "known_classes": engine.artifacts["known_classes"],
        "unknown_class": engine.artifacts["unknown_class"],
    }


@app.get("/api/samples")
def list_samples():
    csv_path = SPLITS_DIR / "blade_splits_cordana.csv"
    if not csv_path.exists():
        return {"samples": []}
    df = pd.read_csv(csv_path)
    test_df = df[df["split"].isin(["source_test_known", "source_test_unknown", "target_test_known", "target_test_unknown"])]
    samples = []
    for cls in ["Healthy", "Pestalotiopsis", "Sigatoka", "Cordana"]:
        for dom in ["Farm_A", "Farm_B"]:
            sub = test_df[(test_df["Class"] == cls) & (test_df["Domain"] == dom)]
            if len(sub) > 0:
                row = sub.iloc[0]
                samples.append(
                    {
                        "label": f"{cls} ({dom} Test{' - Unseen' if cls == 'Cordana' else ''})",
                        "true_class": cls,
                        "domain": dom,
                        "is_unknown_ground_truth": cls == "Cordana",
                        "filename": row["New_Filename"],
                        "path": row["image_path"],
                    }
                )
    return {"samples": samples}


@app.get("/api/metrics")
def get_metrics():
    res_path = RESULTS_DIR / "experiment_results.json"
    if not res_path.exists():
        return {"ready": False}
    with open(res_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/predict")
async def predict(
    osr_method: str = Form("OpenMax"),
    sample_path: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    if file is not None and file.filename:
        raw = await file.read()
        pil_img = Image.open(io.BytesIO(raw))
        src_label = file.filename
    elif sample_path:
        p = Path(sample_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail="Sample image not found")
        pil_img = Image.open(p)
        src_label = p.name
    else:
        raise HTTPException(status_code=400, detail="Provide an uploaded file or sample_path")

    res = engine.predict(pil_img, osr_method=osr_method, source_label=src_label)
    _append_history(res)
    return JSONResponse(res)


@app.get("/api/history")
def get_history():
    return {"history": _load_history()}


@app.delete("/api/history")
def clear_history():
    if HISTORY_PATH.exists():
        HISTORY_PATH.unlink()
    return {"cleared": True}

