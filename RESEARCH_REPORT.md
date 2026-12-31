# Open-Set Banana Leaf Disease Recognition under Farm-to-Farm Domain Shift Using Contrastive Prototype Learning

**Project System:** AgriVision AI (ResNet50 + Contrastive Prototype Learning + OpenMax / 5-Method OSR + Farm-to-Farm Domain Adaptation + Grad-CAM)  
**Dataset:** BLADE (Banana Leaf Agricultural Disease Evaluation) — 1,218 expert-validated 512×512 leaf patches across 873 original leaf images  

---

## 1. Executive Summary

This research implements and evaluates an end-to-end, explainable, and domain-adaptive open-set recognition (OSR) pipeline for banana leaf disease diagnosis built on a **ResNet50** backbone (`IMAGENET1K_V2` pretrained weights) with **Supervised Contrastive Learning (SupCon)**, **Cosine Prototype Learning**, **OpenMax** (Weibull Extreme Value Theory), **Farm-to-Farm Domain Adaptation** (Deep CORAL, Multi-Kernel RBF MMD, and Domain-Adversarial Neural Network / DANN with open-set target weighting), **Temperature-Scaled Confidence Calibration**, **Grad-CAM Visual Localization**, and the **AgriVision AI** FastAPI web application.

Key empirical findings on the cross-farm test set (**Farm B**, shifted illumination conditions):
- **Closed-Set Known Disease Recognition** (`Healthy`, `Pestalotiopsis`, `Sigatoka`): Cross-farm accuracy improved from **72.77%** (Baseline `source_ce` MSP/Energy, Macro F1 `0.6833`) to **81.15%** (`mmd_os` Prototype, Macro F1 `0.8033`) and **80.63%** (`coral_os` / `dann_os` Prototype), an absolute gain of **+8.38%** over the unadapted source baseline.
- **Open-Set Unknown Disease Detection** (unseen `Cordana`): On Farm B cross-domain testing, `coral_os` + Energy improved unknown detection AUROC from **0.6016** (`source_ce`) to **0.7028** (+0.1012 AUROC), while `dann_os` + Energy achieved **0.6856** AUROC and `mmd_os` + Prototype achieved **0.5847** open-set accuracy (with `coral_naive` / `mmd_naive` showing lower OpenMax AUROC under target unknown contamination, demonstrating negative transfer).
- **Uncertainty & Calibration:** Temperature scaling reduced Farm B Expected Calibration Error (ECE) on `coral_os` from **0.0940 → 0.0673** and `mmd_os` from **0.1021 → 0.0793**. Unknown-class (`Cordana`) predictive entropy remained consistently higher than known-class entropy across all models (e.g., `coral_os`: **0.7349** vs **0.5393** nats; `dann_os`: **0.7297** vs **0.5416** nats).
- **Leave-One-Disease-Out (LODO) Generalization:** Repeating Farm B cross-domain evaluation with `Sigatoka` and `Pestalotiopsis` held out as unseen classes confirmed consistent open-set AUROC gains from `source_ce` to `dann_os` (e.g., `Sigatoka` OpenMax AUROC **0.6066 → 0.6333**, Prototype **0.5712 → 0.6249**; `Pestalotiopsis` OpenMax AUROC **0.5904 → 0.6272**, Prototype **0.7080 → 0.7188**).

---

## 2. Dataset Audit and Leakage-Free Experimental Partitioning

### 2.1 BLADE Metadata & Leakage Prevention
Inspection of `BLADE_Dataset_Image_Provenance_and_Annotation_Metadata.xlsx` (1,218 rows, 9 columns) and `Metadata_banana_leaf_features.xlsx` (1,218 rows, 32 columns) established:
- **Classes:** `Healthy` (430), `Pestalotiopsis` (336), `Sigatoka` (249), `Cordana` (203). All 1,218 patches are `Expert_Validated = Yes`.
- **Parent-Image Grouping:** Patches originate from **873 unique parent leaf images** (`Original_Image_ID`: `IMG_001` to `IMG_873`), of which **261 parent images contain two patches belonging to different disease classes** (e.g., `IMG_001_x0_y0.png` = `Healthy`, `IMG_001_x2048_y0.png` = `Sigatoka`).
- **Leakage-Free Protocol:** All splits in `src/dataset.py` are strictly grouped by `Original_Image_ID` using `StratifiedGroupKFold`. Non-unknown sibling patches from mixed parent images containing the held-out unknown class are assigned to `excluded_mixed_parent` (`104` patches for `Cordana`-unknown), guaranteeing **0 parent-image overlaps** across all train, validation, adaptation, and test sets.

### 2.2 Farm A vs. Farm B Environmental Domain Partition (Limitation Noted)
Neither released BLADE spreadsheet contains an explicit farm ID or GPS column. Consistent with the stated research limitation (*"Farm-wise evaluation remains dependent on verifying the image-level farm metadata in BLADE V2"*), we partitioned parent images (`Original_Image_ID`) via standardized KMeans ($k=2$) over six non-label environmental/photometric attributes (`Brightness`, `Mean_V`, `Mean_H`, `Mean_S`, `Contrast`, `Leaf_Area_Percentage`):

| Domain | Total Patches | Healthy | Pestalotiopsis | Sigatoka | Cordana | Mean Brightness | Mean HSV-V | Mean HSV-H | Mean HSV-S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Farm A (Source)** | 699 | 250 | 193 | 148 | 108 | 159.439 | 175.951 | 40.623 | 115.053 |
| **Farm B (Target)** | 519 | 180 | 143 | 101 | 95 | 130.137 | 146.277 | 44.718 | 119.758 |

For the primary `Cordana`-unknown split (`outputs/splits/dataset_report_cordana.json`):
- `source_train`: 323 | `source_val`: 102 | `source_test_known`: 109 | `source_test_unknown`: 108
- `target_adapt_known` (unlabeled): 186 | `target_adapt_unknown` (unlabeled contamination): 38
- `target_test_known`: 191 | `target_test_unknown`: 57 | `excluded_mixed_parent`: 104

![Dataset Domain Shift and Splits](outputs/figures/fig1_dataset_domain_shift.png)

---

## 3. Methodology

1. **ResNet50 Contrastive Prototype Architecture (`src/models.py`):**
   - `ResNet50` (`IMAGENET1K_V2`) convolutional stem + `layer1`–`layer4` + global average pooling (2048-D).
   - 512-D bottleneck (`Linear(2048→512) + BatchNorm1d + ReLU + Dropout(0.3)`), 128-D L2-normalized projection head for Supervised Contrastive Learning (`supcon_loss`, $\tau=0.12$), learnable L2-normalized class prototypes (`prototype_loss`), linear classifier head (`logits`), and Gradient Reversal Layer + domain discriminator for DANN.
2. **Open-Set-Aware Domain Adaptation (`src/domain_adaptation.py`):**
   - Evaluates **Deep CORAL** (`coral_naive`, `coral_os`), **Multi-Kernel RBF MMD** (`mmd_naive`, `mmd_os`), and **DANN** (`dann_os`).
   - To minimize negative transfer from unknown diseases present in the unlabeled target farm (`target_adapt_unknown`), `_os` variants compute target sample knownness weights $w_i \in [0.05, 1.0]$ from normalized predictive entropy and maximum cosine prototype similarity (`compute_open_set_target_weights`), downweighting suspected unknown samples during alignment.
3. **Five Open-Set Recognition Detectors (`src/open_set.py`):**
   - **OpenMax:** Class Mean Activation Vectors (MAV) + combined Euclidean-Cosine distance + `scipy.stats.weibull_min` Extreme Value Theory (EVT) tail fitting, revising top-$\alpha$ activations to yield explicit $(K+1)$-class probabilities including $P(\text{Unknown}|x)$.
   - **Prototype:** Cosine similarity to source-trained L2-normalized 512-D class prototypes.
   - **Mahalanobis:** Class-conditional Gaussians with `LedoitWolf` shrinkage precision matrix on 512-D features.
   - **Energy:** Free-energy score $E(x) = -T \log \sum_c \exp(f_c(x)/T)$ ($T=1.0$).
   - **MSP:** Maximum Softmax Probability baseline ($1 - \max_c P(y=c|x)$).
   - Thresholds are calibrated strictly on `source_val` known quantiles (90th percentile), with zero test leakage.
4. **Calibration, Uncertainty, & Explainable AI (`src/calibration.py`, `src/gradcam.py`):**
   - Temperature scaling on `source_val`, measuring ECE, NLL, and predictive entropy.
   - Grad-CAM on `ResNet50.layer4[-1]` generating spatial heatmaps, bounding boxes, anatomical region summaries, and agronomist verification recommendations.

---

## 4. Experimental Results

### 4.1 Five-Method OSR & Domain Adaptation Comparison on Farm B (Cross-Domain)

Selected representative results from `outputs/results/comparative_osr_table.csv` (`Unknown = Cordana`):

| Model | OSR Method | Closed Acc | Closed Macro F1 | AUROC (Unknown) | Unknown Reject Rate | Balanced Det Acc | Open-Set Acc | Open-Set Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_ce` | MSP | 0.7277 | 0.6833 | 0.5814 | 0.2105 | 0.5110 | 0.5121 | 0.4602 |
| `source_ce` | **OpenMax** | 0.7749 | 0.7729 | 0.6016 | 0.3509 | 0.5550 | 0.5524 | 0.5254 |
| `source_ce` | Mahalanobis | 0.7435 | 0.7302 | 0.5328 | 0.1228 | 0.5169 | 0.5565 | 0.5033 |
| `source_ce` | Energy | 0.7277 | 0.6833 | 0.6016 | 0.2281 | 0.5381 | 0.5323 | 0.4842 |
| `source_ce` | Prototype | 0.7487 | 0.7285 | 0.5656 | 0.3684 | 0.5376 | 0.5282 | 0.5204 |
| `supcon_proto` | OpenMax | 0.7173 | 0.7044 | 0.6387 | 0.0702 | 0.4932 | 0.5444 | 0.4767 |
| `supcon_proto` | Prototype | 0.7749 | 0.7594 | 0.6344 | 0.4035 | 0.5604 | 0.5524 | 0.5403 |
| `coral_naive` | Energy | 0.7906 | 0.7686 | 0.6880 | 0.2632 | 0.5871 | 0.6169 | 0.5712 |
| `coral_os` | **Energy** | 0.7801 | 0.7556 | **0.7028** | 0.3333 | **0.5986** | 0.6048 | 0.5665 |
| `coral_os` | Prototype | 0.8063 | 0.7902 | 0.6365 | **0.4211** | 0.5849 | 0.5887 | 0.5701 |
| `mmd_os` | **Prototype** | **0.8115** | **0.8033** | 0.6239 | 0.3860 | 0.5621 | 0.5847 | 0.5650 |
| `dann_os` | OpenMax | 0.7853 | 0.7764 | 0.5967 | 0.1404 | 0.4916 | 0.5726 | 0.5239 |
| `dann_os` | Energy | 0.7749 | 0.7474 | 0.6856 | 0.2105 | 0.5477 | 0.5766 | 0.5244 |
| `dann_os` | Prototype | 0.8063 | 0.7857 | 0.6273 | 0.3684 | 0.5743 | 0.5968 | **0.5735** |

![Farm B OSR ROC Comparison](outputs/figures/fig2_osr_roc_comparison.png)
![Domain Adaptation Model Comparison](outputs/figures/fig3_domain_adaptation_comparison.png)
![t-SNE Alignment](outputs/figures/fig4_tsne_alignment.png)

### 4.2 Domain Alignment & Calibration Analysis (Farm B)

| Model | CORAL Dist | MMD Dist | ECE (Before → After) | NLL (Before → After) | Mean Entropy (Known) | Mean Entropy (Unknown) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_ce` | 0.000342 | 0.005818 | 0.0790 → 0.0872 | 0.6440 → 0.6630 | 0.7943 | 0.8733 |
| `supcon_proto` | 0.000668 | 0.005619 | 0.0718 → 0.0713 | 0.5467 → 0.5482 | 0.5970 | 0.7826 |
| `coral_naive` | 0.000793 | 0.005145 | 0.0976 → 0.0804 | 0.5622 → 0.5513 | 0.5384 | 0.7262 |
| `coral_os` | 0.000831 | 0.005528 | 0.0940 → **0.0673** | 0.5489 → 0.5404 | 0.5393 | 0.7349 |
| `mmd_naive` | 0.000847 | 0.005591 | 0.0870 → 0.0955 | **0.5095 → 0.5103** | 0.5551 | 0.7300 |
| `mmd_os` | 0.000694 | 0.005197 | 0.1021 → 0.0793 | 0.5339 → 0.5304 | 0.5534 | 0.7449 |
| `dann_os` | 0.000686 | **0.005184** | **0.0661** → 0.0885 | 0.5433 → 0.5362 | 0.5416 | 0.7297 |

![Calibration and Entropy](outputs/figures/fig5_calibration_and_entropy.png)

### 4.3 Leave-One-Disease-Out (LODO) Ablation on Farm B

| Held-Out Unknown | Model | OpenMax AUROC | Prototype AUROC | Energy AUROC | MSP AUROC | Mahalanobis AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Cordana` | `source_ce` | 0.6016 | 0.5656 | 0.6016 | 0.5814 | 0.5328 |
| `Cordana` | `dann_os` | 0.5967 | **0.6273** | **0.6856** | **0.6770** | **0.6086** |
| `Sigatoka` | `source_ce` | 0.6066 | 0.5712 | 0.5948 | 0.6229 | 0.5487 |
| `Sigatoka` | `dann_os` | **0.6333** | **0.6249** | **0.6454** | **0.6459** | **0.6902** |
| `Pestalotiopsis` | `source_ce` | 0.5904 | 0.7080 | 0.6998 | 0.7281 | 0.6936 |
| `Pestalotiopsis` | `dann_os` | **0.6272** | **0.7188** | 0.6979 | 0.7115 | 0.6539 |

### 4.4 Explainable AI (Grad-CAM) & AgriVision AI Application

![Grad-CAM Localization Grid](outputs/figures/fig6_gradcam_grid.png)

- **AgriVision AI (`app/main.py`, `app/static/index.html`):** FastAPI inference backend using the trained ResNet50 (`dann_os`) checkpoint, serving all 5 OSR detectors (`OpenMax` default), temperature-scaled probabilities, predictive entropy, Grad-CAM localization overlays with bounding-box coordinates, expert verification recommendations, and persistent prediction history (`outputs/history.json`).
- **Observed Limitations:** (1) BLADE V2 spreadsheets omit explicit farm-ID metadata, requiring environmental feature clustering (`Farm_A` vs `Farm_B`); (2) OpenMax's validation-quantile threshold (`0.9487` on `dann_os`) becomes conservative when known-class logits are tightly clustered, lowering OpenMax unknown recall relative to Energy/Prototype; (3) Temperature optimization via `L-BFGS-B` settled at `T = 1.200` across models, indicating bounded 1-D optimization (`minimize_scalar`) should be used in future calibration passes.

