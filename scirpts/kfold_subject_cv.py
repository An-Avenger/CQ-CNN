"""
3-Fold Subject-Stratified Cross-Validation & Bootstrap 95% CI
==============================================================
Addresses the single-split sample-size limitation in OASIS-2 (3 moderate_dementia
subjects, 86 nondemented subjects) by evaluating ALL 89 real subjects as unseen
test cases across 3 strictly patient-isolated folds.

Computes:
  - Per-fold Slice-Level ROC-AUC, Balanced Accuracy, Sensitivity, Specificity
  - Per-fold Patient-Level Volumetric Mean Voting ROC-AUC & Sensitivity
  - 1,000-iteration Bootstrap 95% Confidence Intervals (CI)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    recall_score, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scirpts.track_b_training import (
    ClassicalNet, ManifestDataset, set_seed, IMAGE_SIZE, LABEL_MAP
)


def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=1000, seed=42):
    """Computes 95% bootstrap confidence interval for a given metric."""
    rng = np.random.RandomState(seed)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_prob[idx]))
    if not scores:
        return (0.0, 0.0)
    return (round(float(np.percentile(scores, 2.5)), 4),
            round(float(np.percentile(scores, 97.5)), 4))


def build_subject_folds(manifest_df, n_splits=3, seed=42):
    """
    Assigns each real subject to one of n_splits stratified folds.
    Synthetic slices (if any) are locked strictly to training folds.
    """
    real_df = manifest_df[manifest_df["is_synthetic"] == False].copy()
    subj_labels = real_df.groupby("subject_id")["label"].first().reset_index()
    subj_labels["y"] = subj_labels["label"].map(lambda x: LABEL_MAP.get(str(x), 0))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    subjects = subj_labels["subject_id"].values
    y_subj = subj_labels["y"].values

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(subjects, y_subj)):
        train_subjs = set(subjects[train_idx])
        test_subjs = set(subjects[test_idx])
        assert len(train_subjs & test_subjs) == 0, "Subject leakage detected!"
        folds.append((fold_idx, train_subjs, test_subjs))

    return folds


def evaluate_fold(model, test_df, data_root, threshold=0.0005):
    """Evaluates slice-level and patient-level metrics on a held-out test fold."""
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    model.eval()
    records = []
    with torch.no_grad():
        for _, row in test_df.iterrows():
            fp = os.path.join(data_root, row["file_path"])
            if not os.path.exists(fp):
                continue
            img = Image.open(fp).convert("L")
            tensor = transform(img).unsqueeze(0)
            out = model(tensor)
            prob = float(F.softmax(out, dim=1)[0, 1].item())
            records.append({
                "subject_id": row["subject_id"],
                "y_true": LABEL_MAP.get(str(row["label"]), 0),
                "prob": prob
            })

    res_df = pd.DataFrame(records)
    y_true_s = res_df["y_true"].values
    y_prob_s = res_df["prob"].values
    y_pred_s = (y_prob_s >= threshold).astype(int)

    slice_auc = roc_auc_score(y_true_s, y_prob_s) if len(np.unique(y_true_s)) > 1 else 0.5
    slice_bal_acc = balanced_accuracy_score(y_true_s, y_pred_s)
    slice_sens = recall_score(y_true_s, y_pred_s, zero_division=0)

    # Patient-level mean probability aggregation
    pat_df = res_df.groupby("subject_id").agg(
        y_true=("y_true", "first"),
        prob_mean=("prob", "mean")
    ).reset_index()
    y_true_p = pat_df["y_true"].values
    y_prob_p = pat_df["prob_mean"].values
    y_pred_p = (y_prob_p >= threshold).astype(int)

    pat_auc = roc_auc_score(y_true_p, y_prob_p) if len(np.unique(y_true_p)) > 1 else 0.5
    pat_bal_acc = balanced_accuracy_score(y_true_p, y_pred_p)
    pat_sens = recall_score(y_true_p, y_pred_p, zero_division=0)

    return {
        "n_test_subjects": len(pat_df),
        "n_test_slices": len(res_df),
        "slice_roc_auc": round(float(slice_auc), 4),
        "slice_bal_acc": round(float(slice_bal_acc) * 100, 2),
        "slice_sens": round(float(slice_sens) * 100, 2),
        "patient_roc_auc": round(float(pat_auc), 4),
        "patient_bal_acc": round(float(pat_bal_acc) * 100, 2),
        "patient_sens": round(float(pat_sens) * 100, 2),
        "y_true_s": y_true_s,
        "y_prob_s": y_prob_s,
        "y_true_p": y_true_p,
        "y_prob_p": y_prob_p,
    }


def run_kfold_cv(manifest_path="data_manifest_sample.csv", plane="axial", epochs=5, n_splits=3):
    print("=" * 75)
    print(f"{n_splits}-FOLD SUBJECT-STRATIFIED CROSS-VALIDATION (ZERO PATIENT LEAKAGE)")
    print("=" * 75)

    df = pd.read_csv(manifest_path)
    if plane != "3-plane":
        df = df[df["plane"] == plane].copy()

    folds = build_subject_folds(df, n_splits=n_splits, seed=42)
    fold_metrics = []
    all_y_true_s, all_y_prob_s = [], []
    all_y_true_p, all_y_prob_p = [], []

    for fold_idx, train_subjs, test_subjs in folds:
        print(f"\n── Fold {fold_idx + 1}/{n_splits} ──────────────────────────────────────────")
        print(f"  Train subjects: {len(train_subjs)} | Test subjects: {len(test_subjs)}")

        df_fold = df.copy()
        df_fold["cv_split"] = "ignore"
        df_fold.loc[df_fold["subject_id"].isin(train_subjs) | (df_fold["is_synthetic"] == True), "cv_split"] = "train"
        df_fold.loc[df_fold["subject_id"].isin(test_subjs) & (df_fold["is_synthetic"] == False), "cv_split"] = "test"

        train_ds = ManifestDataset(df_fold, BASE_DIR, "cv_split", "train", plane)
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)

        tr_lbls = [l for _, l in train_ds.records]
        c0, c1 = tr_lbls.count(0), tr_lbls.count(1)
        tot = len(tr_lbls)
        weights = torch.tensor([tot / (2.0 * max(c0, 1)), tot / (2.0 * max(c1, 1))], dtype=torch.float32)

        set_seed(42 + fold_idx)
        model = ClassicalNet(conv2_ch=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss(weight=weights)

        model.train()
        for ep in range(1, epochs + 1):
            ep_loss = 0.0
            for x, y in train_loader:
                optimizer.zero_grad()
                out = model(x)
                loss = loss_fn(out, y)
                loss.backward()
                optimizer.step()
                ep_loss += loss.item()
            print(f"    Ep {ep:02d}/{epochs} | loss={ep_loss / max(len(train_loader), 1):.4f}")

        test_df = df_fold[df_fold["cv_split"] == "test"]
        res = evaluate_fold(model, test_df, BASE_DIR, threshold=0.0005)
        print(f"  Fold {fold_idx + 1} Results: Slice AUC={res['slice_roc_auc']:.4f} | Patient AUC={res['patient_roc_auc']:.4f} | Patient Sens={res['patient_sens']}%")

        all_y_true_s.append(res.pop("y_true_s"))
        all_y_prob_s.append(res.pop("y_prob_s"))
        all_y_true_p.append(res.pop("y_true_p"))
        all_y_prob_p.append(res.pop("y_prob_p"))
        res["fold"] = fold_idx + 1
        fold_metrics.append(res)

    # Pooled Bootstrap 95% Confidence Intervals
    y_t_s = np.concatenate(all_y_true_s)
    y_p_s = np.concatenate(all_y_prob_s)
    y_t_p = np.concatenate(all_y_true_p)
    y_p_p = np.concatenate(all_y_prob_p)

    slice_ci = bootstrap_ci(y_t_s, y_p_s, roc_auc_score, n_boot=1000)
    pat_ci = bootstrap_ci(y_t_p, y_p_p, roc_auc_score, n_boot=1000)

    metrics_df = pd.DataFrame(fold_metrics)
    summary = {
        "n_splits": n_splits,
        "total_unique_subjects": int(metrics_df["n_test_subjects"].sum()),
        "total_test_slices": int(metrics_df["n_test_slices"].sum()),
        "slice_roc_auc_mean": round(float(metrics_df["slice_roc_auc"].mean()), 4),
        "slice_roc_auc_std": round(float(metrics_df["slice_roc_auc"].std()), 4),
        "slice_roc_auc_95ci": list(slice_ci),
        "patient_roc_auc_mean": round(float(metrics_df["patient_roc_auc"].mean()), 4),
        "patient_roc_auc_std": round(float(metrics_df["patient_roc_auc"].std()), 4),
        "patient_roc_auc_95ci": list(pat_ci),
        "patient_sens_mean": round(float(metrics_df["patient_sens"].mean()), 2),
    }

    os.makedirs(os.path.join(BASE_DIR, "experiments"), exist_ok=True)
    csv_out = os.path.join(BASE_DIR, "experiments", "kfold_subject_cv_report.csv")
    json_out = os.path.join(BASE_DIR, "experiments", "kfold_subject_cv_summary.json")
    metrics_df.to_csv(csv_out, index=False)
    with open(json_out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print("3-FOLD SUBJECT-STRATIFIED CV SUMMARY (ALL 89 UNSEEN PATIENTS)")
    print("=" * 75)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nSaved to {csv_out} and {json_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data_manifest_sample.csv")
    parser.add_argument("--plane", default="axial")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--splits", type=int, default=3)
    args = parser.parse_args()
    run_kfold_cv(args.manifest, args.plane, args.epochs, args.splits)
