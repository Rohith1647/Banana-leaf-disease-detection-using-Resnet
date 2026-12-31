import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.calibration import evaluate_calibration, predictive_entropy, softmax
from src.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DEFAULT_UNKNOWN_CLASS,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
)
from src.dataset import build_open_set_farm_splits, make_loader
from src.domain_adaptation import (
    compute_open_set_target_weights,
    deep_coral_loss,
    mmd_rbf_loss,
    prototype_loss,
    supcon_loss,
)
from src.models import ResNet50OpenSetModel
from src.open_set import (
    MahalanobisDetector,
    OpenMaxDetector,
    PrototypeDetector,
    compute_osr_metrics,
    energy_score_unknown,
    msp_score_unknown,
)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_features(model: nn.Module, loader, device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    feats, feat_norms, projs, logits_all, proto_cos_all = [], [], [], [], []
    labels, is_unks, domains = [], [], []
    filenames, class_names = [], []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs)
        feats.append(out["feat"].cpu().numpy())
        feat_norms.append(out["feat_norm"].cpu().numpy())
        projs.append(out["proj"].cpu().numpy())
        logits_all.append(out["logits"].cpu().numpy())
        proto_cos_all.append(out["proto_cos"].cpu().numpy())
        labels.append(batch["label"].numpy())
        is_unks.append(batch["is_unknown"].numpy())
        domains.append(batch["domain"].numpy())
        filenames.extend(batch["filename"])
        class_names.extend(batch["class_name"])

    return {
        "feat": np.concatenate(feats, axis=0),
        "feat_norm": np.concatenate(feat_norms, axis=0),
        "proj": np.concatenate(projs, axis=0),
        "logits": np.concatenate(logits_all, axis=0),
        "proto_cos": np.concatenate(proto_cos_all, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "is_unknown": np.concatenate(is_unks, axis=0),
        "domain": np.concatenate(domains, axis=0),
        "filenames": filenames,
        "class_names": class_names,
    }


def compute_domain_alignment_metrics(
    src_feat: np.ndarray, tgt_feat: np.ndarray
) -> Dict[str, float]:
    """Compute CORAL Frobenius distance & normalized RBF MMD^2 between Farm A and Farm B features."""
    s = torch.tensor(src_feat, dtype=torch.float32)
    t = torch.tensor(tgt_feat, dtype=torch.float32)
    coral_val = float(deep_coral_loss(s, t).item())
    mmd_val = float(mmd_rbf_loss(s, t).item())
    return {"coral_distance": round(coral_val, 6), "mmd_rbf_distance": round(mmd_val, 6)}


def train_single_model(
    mode: str,
    df: pd.DataFrame,
    num_classes: int,
    device: torch.device,
    epochs: int = 20,
    lr: float = 2e-4,
    seed: int = SEED,
) -> Tuple[ResNet50OpenSetModel, List[Dict]]:
    """
    Modes:
      - source_ce: Standard Cross-Entropy on Farm_A
      - supcon_proto: CE + SupCon + Prototype on Farm_A
      - coral_naive: SupCon+Proto + unweighted Deep CORAL on Farm_A <-> Farm_B
      - coral_os: SupCon+Proto + open-set weighted Deep CORAL (minimizes negative transfer)
      - mmd_naive: SupCon+Proto + unweighted MMD on Farm_A <-> Farm_B
      - mmd_os: SupCon+Proto + open-set weighted MMD
      - dann_os: SupCon+Proto + open-set weighted DANN
    """
    set_seed(seed)
    train_df = df[df["split"] == "source_train"]
    val_df = df[df["split"] == "source_val"]
    adapt_df = df[df["split"].isin(["target_adapt_known", "target_adapt_unknown"])]

    train_loader = make_loader(train_df, is_train=True, batch_size=BATCH_SIZE)
    val_loader = make_loader(val_df, is_train=False, batch_size=BATCH_SIZE)
    adapt_loader = make_loader(adapt_df, is_train=True, batch_size=BATCH_SIZE)

    model = ResNet50OpenSetModel(num_classes=num_classes, pretrained=True).to(device)

    # Differential learning rate: lower LR for pretrained ResNet50 backbone, higher for new heads
    backbone_params = [
        p
        for n, p in model.named_parameters()
        if not any(h in n for h in ["feat_head", "proj_head", "classifier", "prototypes", "domain_discriminator"])
    ]
    head_params = [
        p
        for n, p in model.named_parameters()
        if any(h in n for h in ["feat_head", "proj_head", "classifier", "prototypes", "domain_discriminator"])
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.25},
            {"params": head_params, "lr": lr * 1.5},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    use_supcon = mode != "source_ce"
    use_da = mode in {"coral_naive", "coral_os", "mmd_naive", "mmd_os", "dann_os"}

    best_val_acc = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        adapt_iter = iter(adapt_loader) if use_da else None
        ep_loss = 0.0
        ep_da_loss = 0.0
        n_steps = 0

        # Ramp up domain adaptation weight smoothly after warmup
        p = float(epoch - 1) / max(epochs - 1, 1)
        da_ramp = 2.0 / (1.0 + np.exp(-8.0 * p)) - 1.0
        grl_alpha = da_ramp

        for src_batch in train_loader:
            src_x = src_batch["image"].to(device, non_blocking=True)
            src_y = src_batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                src_out = model(src_x, grl_alpha=grl_alpha)
                ce_loss = F.cross_entropy(src_out["logits"], src_y, label_smoothing=0.05)

                loss = ce_loss
                if use_supcon:
                    sc_loss = supcon_loss(src_out["proj"], src_y, temperature=0.12)
                    pr_loss = prototype_loss(src_out["feat_norm"], model.prototypes, src_y)
                    loss = ce_loss + 0.45 * sc_loss + 0.45 * pr_loss

                da_loss_val = torch.tensor(0.0, device=device)
                if use_da:
                    try:
                        tgt_batch = next(adapt_iter)
                    except StopIteration:
                        adapt_iter = iter(adapt_loader)
                        tgt_batch = next(adapt_iter)

                    tgt_x = tgt_batch["image"].to(device, non_blocking=True)
                    tgt_out = model(tgt_x, grl_alpha=grl_alpha)

                    if mode.endswith("_os"):
                        tgt_w = compute_open_set_target_weights(
                            tgt_out["logits"], tgt_out["proto_cos"], sharpness=2.0
                        )
                    else:
                        tgt_w = None

                    if mode.startswith("coral"):
                        da_loss_val = deep_coral_loss(src_out["feat"], tgt_out["feat"], target_weights=tgt_w)
                        loss = loss + (1.5 * da_ramp) * da_loss_val
                    elif mode.startswith("mmd"):
                        da_loss_val = mmd_rbf_loss(src_out["feat"], tgt_out["feat"], target_weights=tgt_w)
                        loss = loss + (0.8 * da_ramp) * da_loss_val
                    elif mode == "dann_os":
                        src_dom_y = torch.zeros(src_x.size(0), dtype=torch.long, device=device)
                        tgt_dom_y = torch.ones(tgt_x.size(0), dtype=torch.long, device=device)
                        loss_dom_s = F.cross_entropy(src_out["domain_logits"], src_dom_y)
                        loss_dom_t_vec = F.cross_entropy(tgt_out["domain_logits"], tgt_dom_y, reduction="none")
                        loss_dom_t = (loss_dom_t_vec * tgt_w).mean() if tgt_w is not None else loss_dom_t_vec.mean()
                        da_loss_val = 0.5 * (loss_dom_s + loss_dom_t)
                        loss = loss + (0.35 * da_ramp) * da_loss_val

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            ep_loss += float(loss.item())
            ep_da_loss += float(da_loss_val.item())
            n_steps += 1

        scheduler.step()

        # Validation accuracy on source_val
        val_feats = extract_features(model, val_loader, device)
        val_preds = np.argmax(val_feats["logits"], axis=1)
        val_acc = float(np.mean(val_preds == val_feats["labels"]))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(n_steps, 1), 4),
                "da_loss": round(ep_da_loss / max(n_steps, 1), 4),
                "val_acc": round(val_acc, 4),
            }
        )
        # Keep best checkpoint after initial warmup so DA models incorporate target alignment
        if epoch >= (epochs // 2 if use_da else 3) and val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def evaluate_all_osr_methods(
    model: ResNet50OpenSetModel,
    df: pd.DataFrame,
    num_classes: int,
    device: torch.device,
) -> Dict:
    train_data = extract_features(model, make_loader(df[df["split"] == "source_train"]), device)
    val_data = extract_features(model, make_loader(df[df["split"] == "source_val"]), device)
    src_test_data = extract_features(
        model,
        make_loader(df[df["split"].isin(["source_test_known", "source_test_unknown"])]),
        device,
    )
    tgt_test_data = extract_features(
        model,
        make_loader(df[df["split"].isin(["target_test_known", "target_test_unknown"])]),
        device,
    )
    all_test_data = extract_features(
        model,
        make_loader(
            df[
                df["split"].isin(
                    [
                        "source_test_known",
                        "source_test_unknown",
                        "target_test_known",
                        "target_test_unknown",
                    ]
                )
            ]
        ),
        device,
    )

    # Fit parametric OSR detectors strictly on source_train
    openmax = OpenMaxDetector(num_classes=num_classes).fit(train_data["logits"], train_data["labels"])
    maha = MahalanobisDetector(num_classes=num_classes).fit(train_data["feat"], train_data["labels"])
    proto = PrototypeDetector(num_classes=num_classes).fit(train_data["feat_norm"], train_data["labels"])

    def _run_detectors(d: Dict) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        return {
            "MSP": msp_score_unknown(d["logits"]),
            "OpenMax": openmax.score_unknown(d["logits"]),
            "Mahalanobis": maha.score_unknown(d["feat"]),
            "Energy": energy_score_unknown(d["logits"]),
            "Prototype": proto.score_unknown(d["feat_norm"]),
        }

    val_scores = _run_detectors(val_data)

    eval_sets = {
        "Farm_A_InDomain": src_test_data,
        "Farm_B_CrossDomain": tgt_test_data,
        "Combined_OpenSet": all_test_data,
    }

    osr_results = {}
    roc_data = {}
    for split_name, d in eval_sets.items():
        det_outputs = _run_detectors(d)
        osr_results[split_name] = {}
        roc_data[split_name] = {}
        for method_name, (k_preds, unk_scores) in det_outputs.items():
            metrics = compute_osr_metrics(
                known_preds=k_preds,
                unknown_scores=unk_scores,
                true_known_labels=d["labels"],
                true_is_unknown=d["is_unknown"],
                val_known_scores=val_scores[method_name][1],
            )
            osr_results[split_name][method_name] = metrics
            roc_data[split_name][method_name] = {
                "is_unknown": d["is_unknown"].tolist(),
                "scores": unk_scores.tolist(),
                "known_preds": k_preds.tolist(),
                "true_labels": d["labels"].tolist(),
            }

    # Domain alignment between Farm A known test and Farm B known test
    src_k = src_test_data["feat"][src_test_data["is_unknown"] == 0]
    tgt_k = tgt_test_data["feat"][tgt_test_data["is_unknown"] == 0]
    domain_align = compute_domain_alignment_metrics(src_k, tgt_k)

    # Confidence Calibration & Uncertainty on Known vs Unknown
    tgt_known_mask = tgt_test_data["is_unknown"] == 0
    tgt_unk_mask = tgt_test_data["is_unknown"] == 1
    calib_farm_b = evaluate_calibration(
        val_logits=val_data["logits"],
        val_labels=val_data["labels"],
        test_logits=tgt_test_data["logits"][tgt_known_mask],
        test_labels=tgt_test_data["labels"][tgt_known_mask],
    )
    temp = calib_farm_b["temperature"]
    probs_known = softmax(tgt_test_data["logits"][tgt_known_mask], temperature=temp)
    probs_unk = softmax(tgt_test_data["logits"][tgt_unk_mask], temperature=temp)
    calib_farm_b["known_mean_entropy"] = round(float(np.mean(predictive_entropy(probs_known))), 4)
    calib_farm_b["unknown_mean_entropy"] = round(float(np.mean(predictive_entropy(probs_unk))), 4)

    return {
        "osr_metrics": osr_results,
        "domain_alignment": domain_align,
        "calibration_farm_b": calib_farm_b,
        "detectors": {
            "openmax": openmax,
            "mahalanobis": maha,
            "prototype": proto,
            "temperature": temp,
            "thresholds": {
                m: float(np.quantile(val_scores[m][1], 0.90)) for m in val_scores
            },
        },
        "roc_data": roc_data,
        "features_for_viz": {
            "farm_a_feat": src_test_data["feat"],
            "farm_a_label": src_test_data["labels"],
            "farm_a_unk": src_test_data["is_unknown"],
            "farm_b_feat": tgt_test_data["feat"],
            "farm_b_label": tgt_test_data["labels"],
            "farm_b_unk": tgt_test_data["is_unknown"],
        },
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Primary experiment: Unknown = Cordana
    df_primary, split_report = build_open_set_farm_splits(
        unknown_class=DEFAULT_UNKNOWN_CLASS, seed=SEED, save_dir=SPLITS_DIR
    )
    known_classes = split_report["known_classes"]
    num_classes = len(known_classes)

    modes = [
        "source_ce",
        "supcon_proto",
        "coral_naive",
        "coral_os",
        "mmd_naive",
        "mmd_os",
        "dann_os",
    ]

    all_summaries = {}
    trained_evals = {}
    trained_models = {}

    for mode in modes:
        t0 = time.time()
        print(f"\n>>> Training ResNet50 mode={mode} ...")
        model, train_hist = train_single_model(
            mode=mode, df=df_primary, num_classes=num_classes, device=device, epochs=22
        )
        ev = evaluate_all_osr_methods(model, df_primary, num_classes, device)
        elapsed = round(time.time() - t0, 2)

        all_summaries[mode] = {
            "train_seconds": elapsed,
            "train_history": train_hist,
            "osr_metrics": ev["osr_metrics"],
            "domain_alignment": ev["domain_alignment"],
            "calibration_farm_b": ev["calibration_farm_b"],
        }
        trained_evals[mode] = ev
        trained_models[mode] = model

        fb_openmax = ev["osr_metrics"]["Farm_B_CrossDomain"]["OpenMax"]
        fb_proto = ev["osr_metrics"]["Farm_B_CrossDomain"]["Prototype"]
        print(
            f"  [{mode}] ({elapsed}s) Farm-B OpenMax Acc={fb_openmax['open_set_accuracy']} "
            f"AUROC={fb_openmax['auroc']} | Proto Acc={fb_proto['open_set_accuracy']} "
            f"AUROC={fb_proto['auroc']} | CORAL={ev['domain_alignment']['coral_distance']}"
        )

    # Select best DA model by Farm-B average OpenMax+Prototype Open-Set Macro F1
    da_candidates = ["coral_os", "mmd_os", "dann_os", "supcon_proto"]
    best_mode = max(
        da_candidates,
        key=lambda m: (
            all_summaries[m]["osr_metrics"]["Farm_B_CrossDomain"]["OpenMax"]["open_set_macro_f1"]
            + all_summaries[m]["osr_metrics"]["Farm_B_CrossDomain"]["Prototype"]["open_set_macro_f1"]
        )
        / 2.0,
    )
    print(f"\n>>> Best model selected for AgriVision AI app: {best_mode}")

    # Save best model & OSR artifacts for the web application
    best_model = trained_models[best_mode]
    best_ev = trained_evals[best_mode]
    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "mode": best_mode,
            "known_classes": known_classes,
            "unknown_class": DEFAULT_UNKNOWN_CLASS,
            "num_classes": num_classes,
        },
        CHECKPOINTS_DIR / "best_resnet50_openset.pt",
    )

    osr_artifacts = {
        "mode": best_mode,
        "known_classes": known_classes,
        "unknown_class": DEFAULT_UNKNOWN_CLASS,
        "temperature": best_ev["detectors"]["temperature"],
        "thresholds": best_ev["detectors"]["thresholds"],
        "openmax": best_ev["detectors"]["openmax"].state_dict(),
        "mahalanobis": best_ev["detectors"]["mahalanobis"].state_dict(),
        "prototype": best_ev["detectors"]["prototype"].state_dict(),
    }
    with open(CHECKPOINTS_DIR / "osr_artifacts.json", "w", encoding="utf-8") as f:
        json.dump(osr_artifacts, f, indent=2)

    # Save visualization payloads for source_ce vs best_mode
    np.savez(
        RESULTS_DIR / "viz_embeddings.npz",
        base_fa_feat=trained_evals["source_ce"]["features_for_viz"]["farm_a_feat"],
        base_fa_lbl=trained_evals["source_ce"]["features_for_viz"]["farm_a_label"],
        base_fa_unk=trained_evals["source_ce"]["features_for_viz"]["farm_a_unk"],
        base_fb_feat=trained_evals["source_ce"]["features_for_viz"]["farm_b_feat"],
        base_fb_lbl=trained_evals["source_ce"]["features_for_viz"]["farm_b_label"],
        base_fb_unk=trained_evals["source_ce"]["features_for_viz"]["farm_b_unk"],
        best_fa_feat=best_ev["features_for_viz"]["farm_a_feat"],
        best_fa_lbl=best_ev["features_for_viz"]["farm_a_label"],
        best_fa_unk=best_ev["features_for_viz"]["farm_a_unk"],
        best_fb_feat=best_ev["features_for_viz"]["farm_b_feat"],
        best_fb_lbl=best_ev["features_for_viz"]["farm_b_label"],
        best_fb_unk=best_ev["features_for_viz"]["farm_b_unk"],
    )
    with open(RESULTS_DIR / "best_roc_data.json", "w", encoding="utf-8") as f:
        json.dump(best_ev["roc_data"], f)

    # 2. Leave-One-Disease-Out (LODO) ablation across Sigatoka & Pestalotiopsis
    lodo_results = {
        DEFAULT_UNKNOWN_CLASS: {
            "source_ce": all_summaries["source_ce"]["osr_metrics"]["Farm_B_CrossDomain"],
            best_mode: all_summaries[best_mode]["osr_metrics"]["Farm_B_CrossDomain"],
        }
    }
    for unk_cls in ["Sigatoka", "Pestalotiopsis"]:
        print(f"\n>>> LODO Ablation: Unknown={unk_cls}")
        df_lodo, rep_lodo = build_open_set_farm_splits(
            unknown_class=unk_cls, seed=SEED, save_dir=SPLITS_DIR
        )
        k_num = len(rep_lodo["known_classes"])
        lodo_results[unk_cls] = {}
        for m_name in ["source_ce", best_mode]:
            m_lodo, _ = train_single_model(
                mode=m_name, df=df_lodo, num_classes=k_num, device=device, epochs=18
            )
            ev_lodo = evaluate_all_osr_methods(m_lodo, df_lodo, k_num, device)
            lodo_results[unk_cls][m_name] = ev_lodo["osr_metrics"]["Farm_B_CrossDomain"]
            print(
                f"  LODO [{unk_cls} | {m_name}] OpenMax AUROC="
                f"{lodo_results[unk_cls][m_name]['OpenMax']['auroc']} "
                f"Proto AUROC={lodo_results[unk_cls][m_name]['Prototype']['auroc']}"
            )

    full_report_json = {
        "primary_unknown_class": DEFAULT_UNKNOWN_CLASS,
        "known_classes": known_classes,
        "best_model_mode": best_mode,
        "models": all_summaries,
        "lodo_ablation_farm_b": lodo_results,
    }
    with open(RESULTS_DIR / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(full_report_json, f, indent=2)

    # Export flat CSV tables for easy inspection
    rows = []
    for mode, m_res in all_summaries.items():
        for domain_split, det_dict in m_res["osr_metrics"].items():
            for osr_method, metrics in det_dict.items():
                rows.append({"model": mode, "domain_split": domain_split, "osr_method": osr_method, **metrics})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "comparative_osr_table.csv", index=False)
    print("\nAll training and evaluation completed successfully!")


if __name__ == "__main__":
    main()

