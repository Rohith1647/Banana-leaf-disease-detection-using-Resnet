import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.config import (
    ALL_CLASSES,
    BATCH_SIZE,
    DEFAULT_KNOWN_CLASSES,
    DEFAULT_UNKNOWN_CLASS,
    ENV_DOMAIN_FEATURES,
    FEATURES_XLSX,
    IMAGE_ROOT,
    IMG_SIZE,
    NUM_WORKERS,
    PROVENANCE_XLSX,
    SEED,
    SPLITS_DIR,
)


def load_blade_metadata() -> pd.DataFrame:
    """Load and merge BLADE provenance and image feature metadata."""
    prov = pd.read_excel(PROVENANCE_XLSX)
    feat = pd.read_excel(FEATURES_XLSX)
    df = prov.merge(
        feat,
        left_on=["New_Filename", "Class"],
        right_on=["Filename", "Class"],
        how="inner",
        validate="one_to_one",
    )
    df["image_path"] = df.apply(
        lambda r: str(IMAGE_ROOT / r["Class"] / r["New_Filename"]), axis=1
    )
    missing = [p for p in df["image_path"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images, e.g. {missing[:3]}")
    return df


def assign_farm_domains(df: pd.DataFrame, seed: int = SEED) -> Tuple[pd.DataFrame, Dict]:
    """
    Assign Farm_A (Source) vs Farm_B (Target) at Original_Image_ID level using
    environmental/photometric metadata (illumination, HSV color profile, leaf foreground ratio).
    """
    df = df.copy()
    parent_env = df.groupby("Original_Image_ID")[ENV_DOMAIN_FEATURES].mean()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(parent_env.values)
    km = KMeans(n_clusters=2, random_state=seed, n_init=20)
    labels = km.fit_predict(X_scaled)

    # Ensure deterministic orientation: Farm_A = higher mean Brightness
    c0_bright = parent_env.loc[labels == 0, "Brightness"].mean()
    c1_bright = parent_env.loc[labels == 1, "Brightness"].mean()
    farm_a_cluster = 0 if c0_bright >= c1_bright else 1

    parent_env["Domain"] = np.where(labels == farm_a_cluster, "Farm_A", "Farm_B")
    df = df.merge(parent_env[["Domain"]], on="Original_Image_ID", how="left")

    summary = {
        "note": (
            "BLADE V2 released spreadsheets do not include explicit Farm IDs; "
            "Farm_A (higher illumination) and Farm_B (lower illumination / shifted field conditions) "
            "are partitioned strictly at Original_Image_ID level via KMeans on environmental features."
        ),
        "features_used": ENV_DOMAIN_FEATURES,
        "domain_stats": df.groupby("Domain")[ENV_DOMAIN_FEATURES].mean().round(3).to_dict(),
        "domain_class_counts": pd.crosstab(df["Domain"], df["Class"]).to_dict(),
    }
    return df, summary


def _grouped_stratified_split(
    sub_df: pd.DataFrame, n_splits: int, seed: int
) -> List[pd.DataFrame]:
    """Split a dataframe into n_splits grouped by Original_Image_ID and stratified by Class."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for _, val_idx in sgkf.split(sub_df, sub_df["Class"], sub_df["Original_Image_ID"]):
        folds.append(sub_df.iloc[val_idx].copy())
    return folds


def build_open_set_farm_splits(
    unknown_class: str = DEFAULT_UNKNOWN_CLASS,
    seed: int = SEED,
    save_dir: Optional[Path] = SPLITS_DIR,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Create leakage-free Farm A / Farm B and Known / Unknown experimental partitions
    grouped strictly by Original_Image_ID.
    """
    df = load_blade_metadata()
    df, domain_summary = assign_farm_domains(df, seed=seed)

    known_classes = [c for c in ALL_CLASSES if c != unknown_class]
    df["is_unknown_class"] = df["Class"] == unknown_class

    unknown_parent_ids = set(df.loc[df["is_unknown_class"], "Original_Image_ID"].unique())
    df["has_unknown_parent"] = df["Original_Image_ID"].isin(unknown_parent_ids)

    df["split"] = "unassigned"

    # 1. Exclude non-unknown sibling patches from mixed parent images to prevent any parent leakage
    sibling_mask = (~df["is_unknown_class"]) & df["has_unknown_parent"]
    df.loc[sibling_mask, "split"] = "excluded_mixed_parent"

    # 2. Farm A Known: 5-fold grouped split -> 3 folds train (60%), 1 fold val (20%), 1 fold test (20%)
    fa_known = df[(df["Domain"] == "Farm_A") & (~df["has_unknown_parent"])]
    fa_folds = _grouped_stratified_split(fa_known, n_splits=5, seed=seed)
    train_ids = set(pd.concat(fa_folds[:3])["Original_Image_ID"])
    val_ids = set(fa_folds[3]["Original_Image_ID"])
    test_fa_ids = set(fa_folds[4]["Original_Image_ID"])

    df.loc[df["Original_Image_ID"].isin(train_ids) & (~df["has_unknown_parent"]), "split"] = "source_train"
    df.loc[df["Original_Image_ID"].isin(val_ids) & (~df["has_unknown_parent"]), "split"] = "source_val"
    df.loc[df["Original_Image_ID"].isin(test_fa_ids) & (~df["has_unknown_parent"]), "split"] = "source_test_known"

    # 3. Farm B Known: 2-fold grouped split -> 50% target_adapt_known, 50% target_test_known
    fb_known = df[(df["Domain"] == "Farm_B") & (~df["has_unknown_parent"])]
    fb_folds = _grouped_stratified_split(fb_known, n_splits=2, seed=seed)
    fb_adapt_ids = set(fb_folds[0]["Original_Image_ID"])
    fb_test_ids = set(fb_folds[1]["Original_Image_ID"])

    df.loc[df["Original_Image_ID"].isin(fb_adapt_ids) & (~df["has_unknown_parent"]), "split"] = "target_adapt_known"
    df.loc[df["Original_Image_ID"].isin(fb_test_ids) & (~df["has_unknown_parent"]), "split"] = "target_test_known"

    # 4. Unknown patches
    fa_unk = df[(df["Domain"] == "Farm_A") & df["is_unknown_class"]]
    df.loc[fa_unk.index, "split"] = "source_test_unknown"

    fb_unk = df[(df["Domain"] == "Farm_B") & df["is_unknown_class"]].copy()
    # Split Farm B unknown parent IDs: 40% unlabeled target_adapt_unknown, 60% target_test_unknown
    fb_unk_parents = sorted(fb_unk["Original_Image_ID"].unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(fb_unk_parents)
    n_adapt_unk = int(round(0.4 * len(fb_unk_parents)))
    adapt_unk_parents = set(fb_unk_parents[:n_adapt_unk])
    df.loc[
        (df["Domain"] == "Farm_B")
        & df["is_unknown_class"]
        & df["Original_Image_ID"].isin(adapt_unk_parents),
        "split",
    ] = "target_adapt_unknown"
    df.loc[
        (df["Domain"] == "Farm_B")
        & df["is_unknown_class"]
        & (~df["Original_Image_ID"].isin(adapt_unk_parents)),
        "split",
    ] = "target_test_unknown"

    # Map known labels
    class_to_idx = {c: i for i, c in enumerate(known_classes)}
    df["known_label"] = df["Class"].map(class_to_idx).fillna(-1).astype(int)

    # Leakage verification across active splits
    active_splits = [
        "source_train",
        "source_val",
        "source_test_known",
        "source_test_unknown",
        "target_adapt_known",
        "target_adapt_unknown",
        "target_test_known",
        "target_test_unknown",
    ]
    split_parent_sets = {
        s: set(df.loc[df["split"] == s, "Original_Image_ID"]) for s in active_splits
    }
    overlaps = []
    for i, s1 in enumerate(active_splits):
        for s2 in active_splits[i + 1 :]:
            inter = split_parent_sets[s1] & split_parent_sets[s2]
            if inter:
                overlaps.append((s1, s2, len(inter)))
    if overlaps:
        raise RuntimeError(f"Parent-image leakage detected across splits: {overlaps}")

    split_counts = pd.crosstab(df["split"], df["Class"]).to_dict()
    report = {
        "unknown_class": unknown_class,
        "known_classes": known_classes,
        "class_to_idx": class_to_idx,
        "total_images": int(len(df)),
        "unique_original_images": int(df["Original_Image_ID"].nunique()),
        "leakage_overlaps": overlaps,
        "split_counts": split_counts,
        "split_totals": df["split"].value_counts().to_dict(),
        "domain_summary": domain_summary,
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        suffix = unknown_class.lower()
        df.to_csv(save_dir / f"blade_splits_{suffix}.csv", index=False)
        with open(save_dir / f"dataset_report_{suffix}.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return df, report


def get_transforms(is_train: bool = False) -> transforms.Compose:
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            normalize,
        ]
    )


_IMAGE_CACHE: Dict[str, Image.Image] = {}


def _load_cached_pil(path: str) -> Image.Image:
    im = _IMAGE_CACHE.get(path)
    if im is None:
        with Image.open(path) as raw:
            im = raw.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        _IMAGE_CACHE[path] = im
    return im


class BladeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = _load_cached_pil(row["image_path"])
        if self.transform is not None:
            img = self.transform(img)
        label = int(row["known_label"])
        is_unknown = int(row["is_unknown_class"])
        domain_id = 0 if row["Domain"] == "Farm_A" else 1
        return {
            "image": img,
            "label": torch.tensor(label, dtype=torch.long),
            "is_unknown": torch.tensor(is_unknown, dtype=torch.long),
            "domain": torch.tensor(domain_id, dtype=torch.long),
            "class_name": row["Class"],
            "filename": row["New_Filename"],
            "image_path": row["image_path"],
        }


def make_loader(
    df: pd.DataFrame,
    is_train: bool = False,
    batch_size: int = BATCH_SIZE,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    if shuffle is None:
        shuffle = is_train
    ds = BladeDataset(df, transform=get_transforms(is_train=is_train))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train and len(ds) > batch_size,
    )


if __name__ == "__main__":
    for unk in ["Cordana", "Sigatoka", "Pestalotiopsis"]:
        _, rep = build_open_set_farm_splits(unknown_class=unk)
        print(f"=== Unknown={unk} | Leakage={len(rep['leakage_overlaps'])} ===")
        for k, v in sorted(rep["split_totals"].items()):
            print(f"  {k:24s}: {v}")

