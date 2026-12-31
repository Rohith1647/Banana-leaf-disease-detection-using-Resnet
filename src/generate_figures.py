import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
import torch

from src.config import CHECKPOINTS_DIR, FIGURES_DIR, RESULTS_DIR, SEED, SPLITS_DIR
from src.dataset import get_transforms
from src.gradcam import ResNet50GradCAM, overlay_gradcam_and_locate
from src.models import ResNet50OpenSetModel

plt.rcParams.update({"font.size": 10, "figure.dpi": 150})


def plot_dataset_domain_shift():
    df = pd.read_csv(SPLITS_DIR / "blade_splits_cordana.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Brightness & Mean_V distributions by Farm
    for dom, color in [("Farm_A", "#2b8cbe"), ("Farm_B", "#e6550d")]:
        sub = df[df["Domain"] == dom]
        axes[0].hist(sub["Brightness"], bins=24, alpha=0.6, label=f"{dom} (n={len(sub)})", color=color)
    axes[0].set_title("Farm A vs Farm B Illumination Shift (Brightness)")
    axes[0].set_xlabel("Image Brightness")
    axes[0].set_ylabel("Patch Count")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Right: Split counts by class
    active = df[df["split"] != "excluded_mixed_parent"]
    ct = pd.crosstab(active["split"], active["Class"])
    ct.plot(kind="barh", stacked=True, ax=axes[1], colormap="viridis")
    axes[1].set_title("Leakage-Free Experimental Partitions (Original_Image_ID Grouped)")
    axes[1].set_xlabel("Patch Count")
    axes[1].set_ylabel("")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_dataset_domain_shift.png")
    plt.close()


def plot_osr_roc_comparison():
    with open(RESULTS_DIR / "best_roc_data.json", "r", encoding="utf-8") as f:
        roc_data = json.load(f)

    fb = roc_data["Farm_B_CrossDomain"]
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    colors = {
        "OpenMax": "#d95f02",
        "Prototype": "#1b9e77",
        "Mahalanobis": "#7570b3",
        "Energy": "#e7298a",
        "MSP": "#666666",
    }
    for method, payload in fb.items():
        y = np.array(payload["is_unknown"])
        s = np.array(payload["scores"])
        fpr, tpr, _ = roc_curve(y, s)
        auc_v = roc_auc_score(y, s)
        ax.plot(fpr, tpr, lw=2.2, color=colors.get(method, "black"), label=f"{method} (AUROC = {auc_v:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
    ax.set_title("Farm B Cross-Domain Open-Set ROC Comparison")
    ax.set_xlabel("False Positive Rate (Known Rejected as Unknown)")
    ax.set_ylabel("True Positive Rate (Unknown Rejection Rate)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_osr_roc_comparison.png")
    plt.close()


def plot_domain_adaptation_comparison():
    with open(RESULTS_DIR / "experiment_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    models = res["models"]
    order = ["source_ce", "supcon_proto", "coral_naive", "coral_os", "mmd_naive", "mmd_os", "dann_os"]
    labels = ["Source CE", "SupCon+Proto", "CORAL Naive", "CORAL OS", "MMD Naive", "MMD OS", "DANN OS"]

    om_auroc = [models[m]["osr_metrics"]["Farm_B_CrossDomain"]["OpenMax"]["auroc"] for m in order]
    pr_auroc = [models[m]["osr_metrics"]["Farm_B_CrossDomain"]["Prototype"]["auroc"] for m in order]
    om_osacc = [models[m]["osr_metrics"]["Farm_B_CrossDomain"]["OpenMax"]["open_set_accuracy"] for m in order]
    coral_d = [models[m]["domain_alignment"]["coral_distance"] for m in order]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(order))
    w = 0.26
    axes[0].bar(x - w, om_auroc, width=w, label="OpenMax AUROC", color="#d95f02")
    axes[0].bar(x, pr_auroc, width=w, label="Prototype AUROC", color="#1b9e77")
    axes[0].bar(x + w, om_osacc, width=w, label="OpenMax Open-Set Acc", color="#386cb0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Farm B Cross-Domain Open-Set Performance by Model")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, coral_d, color="#7570b3")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].set_title("Farm A <-> Farm B Feature Discrepancy (CORAL Distance, Lower = Better)")
    axes[1].set_ylabel("CORAL Distance")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_domain_adaptation_comparison.png")
    plt.close()


def plot_tsne_alignment():
    with open(RESULTS_DIR / "experiment_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    best_mode = res["best_model_mode"]
    known_classes = res["known_classes"]
    unk_cls = res["primary_unknown_class"]

    data = np.load(RESULTS_DIR / "viz_embeddings.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    for ax, prefix, title in [
        (axes[0], "base", "Before Adaptation (Baseline ResNet50 CE)"),
        (axes[1], "best", f"After Adaptation ({best_mode})"),
    ]:
        fa_f, fa_l, fa_u = data[f"{prefix}_fa_feat"], data[f"{prefix}_fa_lbl"], data[f"{prefix}_fa_unk"]
        fb_f, fb_l, fb_u = data[f"{prefix}_fb_feat"], data[f"{prefix}_fb_lbl"], data[f"{prefix}_fb_unk"]
        X = np.vstack([fa_f, fb_f])
        tsne = TSNE(n_components=2, random_state=SEED, perplexity=min(30, len(X) // 5))
        emb = tsne.fit_transform(X)
        n_a = len(fa_f)
        emb_a, emb_b = emb[:n_a], emb[n_a:]

        cmap = ["#1b9e77", "#7570b3", "#e7298a"]
        for c_idx, c_name in enumerate(known_classes):
            ma = (fa_l == c_idx) & (fa_u == 0)
            mb = (fb_l == c_idx) & (fb_u == 0)
            ax.scatter(emb_a[ma, 0], emb_a[ma, 1], c=cmap[c_idx], marker="o", s=26, alpha=0.75, label=f"Farm A: {c_name}")
            ax.scatter(emb_b[mb, 0], emb_b[mb, 1], c=cmap[c_idx], marker="^", s=34, alpha=0.85, edgecolors="k", linewidths=0.4, label=f"Farm B: {c_name}")

        mua = fa_u == 1
        mub = fb_u == 1
        ax.scatter(emb_a[mua, 0], emb_a[mua, 1], c="#d95f02", marker="x", s=36, alpha=0.8, label=f"Farm A: {unk_cls} (Unk)")
        ax.scatter(emb_b[mub, 0], emb_b[mub, 1], c="#ff7f00", marker="*", s=65, alpha=0.95, edgecolors="k", linewidths=0.4, label=f"Farm B: {unk_cls} (Unk)")
        ax.set_title(title)
        ax.grid(alpha=0.2)

    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_tsne_alignment.png", bbox_inches="tight")
    plt.close()


def plot_calibration_and_entropy():
    with open(RESULTS_DIR / "experiment_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    best_mode = res["best_model_mode"]
    cal = res["models"][best_mode]["calibration_farm_b"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: Reliability diagram
    bins_b = cal["before"]["bins"]
    bins_a = cal["after"]["bins"]
    confs_b = [b["avg_confidence"] for b in bins_b if b["count"] > 0]
    accs_b = [b["avg_accuracy"] for b in bins_b if b["count"] > 0]
    confs_a = [b["avg_confidence"] for b in bins_a if b["count"] > 0]
    accs_a = [b["avg_accuracy"] for b in bins_a if b["count"] > 0]

    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[0].plot(confs_b, accs_b, "o-", color="#e6550d", label=f"Uncalibrated (ECE={cal['before']['ece']:.3f})")
    axes[0].plot(confs_a, accs_a, "s-", color="#1b9e77", label=f"Temp Scaled T={cal['temperature']:.2f} (ECE={cal['after']['ece']:.3f})")
    axes[0].set_title(f"Reliability Diagram on Farm B ({best_mode})")
    axes[0].set_xlabel("Predicted Confidence")
    axes[0].set_ylabel("Empirical Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Right: Known vs Unknown Mean Entropy across models
    order = ["source_ce", "supcon_proto", "coral_os", "mmd_os", "dann_os"]
    k_ent = [res["models"][m]["calibration_farm_b"]["known_mean_entropy"] for m in order]
    u_ent = [res["models"][m]["calibration_farm_b"]["unknown_mean_entropy"] for m in order]
    x = np.arange(len(order))
    w = 0.35
    axes[1].bar(x - w / 2, k_ent, width=w, label="Known Classes Entropy", color="#2b8cbe")
    axes[1].bar(x + w / 2, u_ent, width=w, label="Unknown Class Entropy", color="#d95f02")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=15)
    axes[1].set_title("Predictive Entropy: Known vs Unknown Diseases (Farm B)")
    axes[1].set_ylabel("Mean Predictive Entropy (nats)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_calibration_and_entropy.png")
    plt.close()


def plot_gradcam_grid():
    ckpt = torch.load(CHECKPOINTS_DIR / "best_resnet50_openset.pt", map_location="cpu", weights_only=False)
    known_classes = ckpt["known_classes"]
    model = ResNet50OpenSetModel(num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    df = pd.read_csv(SPLITS_DIR / "blade_splits_cordana.csv")
    tf = get_transforms(is_train=False)
    cam_gen = ResNet50GradCAM(model)

    samples = []
    for cls in known_classes + ["Cordana"]:
        sub = df[(df["Class"] == cls) & (df["split"].isin(["target_test_known", "target_test_unknown"]))]
        if len(sub) > 0:
            samples.append(sub.iloc[0])

    fig, axes = plt.subplots(2, len(samples), figsize=(3.6 * len(samples), 6.8))
    for i, row in enumerate(samples):
        pil_img = Image.open(row["image_path"]).convert("RGB")
        x = tf(pil_img).unsqueeze(0)
        cam_map, pred_idx = cam_gen.generate(x)
        loc = overlay_gradcam_and_locate(pil_img, cam_map)

        axes[0, i].imshow(pil_img)
        axes[0, i].set_title(f"True: {row['Class']}\n({row['Domain']})", fontsize=9.5)
        axes[0, i].axis("off")

        axes[1, i].imshow(loc["overlay_image"])
        axes[1, i].set_title(f"Grad-CAM (Focus: {known_classes[pred_idx]})\n{loc['region_summary']}", fontsize=8.5)
        axes[1, i].axis("off")

    cam_gen.remove_hooks()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_gradcam_grid.png")
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_dataset_domain_shift()
    plot_osr_roc_comparison()
    plot_domain_adaptation_comparison()
    plot_tsne_alignment()
    plot_calibration_and_entropy()
    plot_gradcam_grid()
    print("Generated all 6 figures in", FIGURES_DIR)


if __name__ == "__main__":
    main()

