"""Exploratory Data Analysis (Plan Step 6) across all four project datasets.

Computes class balance across splits, raw feature distributions/skewness, Spambase log1p
validation (Decision D8), training-set correlation matrices, and near-duplicate feature pairs.

Usage:
    .venv/bin/python scripts/run_eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.datasets import load_raw, prepare_data  # noqa: E402
from src.utils.repro import PROJECT_ROOT, load_config  # noqa: E402

DATASETS = {
    "breast_cancer": ("Breast Cancer", "target_breast_cancer_resnet"),
    "spambase": ("Spambase", "target_spambase_resnet"),
    "magic": ("MAGIC", "target_magic_resnet"),
    "covtype_binary": ("Covertype", "target_covtype_binary_resnet"),
}
TAB = PROJECT_ROOT / "report" / "tables"
FIG = PROJECT_ROOT / "report" / "figures"


def save_table(df: pd.DataFrame, name: str, floatfmt: str = "%.3f", note: str = "") -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = [note, ""] if note else []
    lines.extend(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"])
    for _, r in df.iterrows():
        cells = [
            ("n/a" if np.isnan(v) else floatfmt % v) if isinstance(v, (float, np.floating)) and not isinstance(v, bool) else str(v)
            for v in r
        ]
        lines.append("| " + " | ".join(cells) + " |")
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summary_rows, corr_rows = [], []
    corr_mats = {}
    skew_by_ds = {}
    split_rates = {}

    for ds, (ds_label, target_run) in DATASETS.items():
        dcfg = load_config(PROJECT_ROOT / "runs" / target_run / "config.yaml")["data"]
        b = prepare_data(
            dcfg["name"],
            split_seed=dcfg["split_seed"],
            val_frac=dcfg["val_frac"],
            test_frac=dcfg["test_frac"],
            log1p=dcfg.get("log1p", False),
            max_samples=dcfg.get("max_samples"),
        )
        X_raw, y_raw, names = load_raw(
            dcfg["name"],
            max_samples=dcfg.get("max_samples"),
            subsample_seed=dcfg["split_seed"],
        )
        X_tr_raw = X_raw[b.idx_train]
        sk_raw = np.abs(skew(X_tr_raw, axis=0))
        sk_proc = np.abs(skew(b.X_train, axis=0))
        skew_by_ds[ds] = (sk_raw, sk_proc)
        split_rates[ds] = (
            float(b.y_train.mean()),
            float(b.y_val.mean()),
            float(b.y_test.mean()),
            len(b.y_train),
            len(b.y_val),
            len(b.y_test),
        )

        C = np.corrcoef(b.X_train.T)
        corr_mats[ds] = (C, names)
        n_90, n_95 = 0, 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                r = float(C[i, j])
                if abs(r) >= 0.90:
                    n_90 += 1
                    if abs(r) >= 0.95:
                        n_95 += 1
                    corr_rows.append(
                        {
                            "dataset": ds_label,
                            "feature_1": names[i],
                            "feature_2": names[j],
                            "r": r,
                            "abs_r": abs(r),
                            "near_duplicate_0.95": abs(r) >= 0.95,
                        }
                    )

        summary_rows.append(
            {
                "dataset": ds_label,
                "n_total": len(y_raw),
                "n_features": b.n_features,
                "train / val / test": f"{len(b.y_train)} / {len(b.y_val)} / {len(b.y_test)}",
                "pos_rate (train/val/test)": f"{b.y_train.mean():.3f} / {b.y_val.mean():.3f} / {b.y_test.mean():.3f}",
                "log1p": bool(dcfg.get("log1p", False)),
                "median |skew| (raw)": float(np.median(sk_raw)),
                "max |skew| (raw)": float(np.max(sk_raw)),
                "median |skew| (preprocessed)": float(np.median(sk_proc)),
                "max |skew| (preprocessed)": float(np.max(sk_proc)),
                "pairs |r|>=0.90": n_90,
                "pairs |r|>=0.95": n_95,
            }
        )

    save_table(
        pd.DataFrame(summary_rows),
        "eda_dataset_summary",
        "%.2f",
        note="Training-split summary across all four datasets (class balance, feature skewness, and correlated pairs).",
    )
    corr_df = pd.DataFrame(corr_rows).sort_values(["dataset", "abs_r"], ascending=[True, False])
    save_table(
        corr_df,
        "eda_correlated_pairs",
        "%.4f",
        note="All feature pairs with |r| >= 0.90 on the preprocessed training split.",
    )

    # Spambase D8 validation: raw vs log1p skewness and LogisticRegression performance
    spam_cfg = load_config(PROJECT_ROOT / "runs" / "target_spambase_resnet" / "config.yaml")["data"]
    spam_rows = []
    for use_log in (False, True):
        bs = prepare_data("spambase", split_seed=spam_cfg["split_seed"], val_frac=spam_cfg["val_frac"],
                          test_frac=spam_cfg["test_frac"], log1p=use_log)
        sk = np.abs(skew(bs.X_train, axis=0))
        best_c, best_val_auc, best_clf = None, -1.0, None
        for C_val in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=C_val, max_iter=2000).fit(bs.X_train, bs.y_train)
            auc = roc_auc_score(bs.y_val, clf.predict_proba(bs.X_val)[:, 1])
            if auc > best_val_auc:
                best_c, best_val_auc, best_clf = C_val, auc, clf
        test_prob = best_clf.predict_proba(bs.X_test)[:, 1]
        spam_rows.append(
            {
                "preprocessing": "log1p + standardize" if use_log else "raw + standardize",
                "median |skew|": float(np.median(sk)),
                "p90 |skew|": float(np.percentile(sk, 90)),
                "max |skew|": float(np.max(sk)),
                "best C (val AUC)": best_c,
                "val AUC": float(best_val_auc),
                "test accuracy": float(accuracy_score(bs.y_test, best_clf.predict(bs.X_test))),
                "test AUC": float(roc_auc_score(bs.y_test, test_prob)),
            }
        )
    save_table(
        pd.DataFrame(spam_rows),
        "eda_spambase_log1p",
        "%.4f",
        note="Decision D8 validation: Spambase feature skewness and linear reference performance without vs with log1p.",
    )

    # Figure 1: Class balance across splits & feature skewness (incl. Spambase raw vs log1p)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ds_keys = list(DATASETS)
    x = np.arange(len(ds_keys))
    w = 0.25
    for idx_s, (sname, col) in enumerate((("train", "#4c78a8"), ("val", "#f58518"), ("test", "#54a24b"))):
        vals = [split_rates[k][idx_s] for k in ds_keys]
        ax[0].bar(x + (idx_s - 1) * w, vals, width=w, color=col, label=sname)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([DATASETS[k][0] for k in ds_keys], rotation=20, ha="right")
    ax[0].set_ylim(0, 0.8)
    ax[0].set_ylabel("positive class fraction")
    ax[0].set_title("Stratified split class balance")
    ax[0].legend()
    ax[0].grid(axis="y", alpha=0.3)

    bp = ax[1].boxplot([skew_by_ds[k][0] for k in ds_keys], tick_labels=[DATASETS[k][0] for k in ds_keys], showfliers=True)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("|skewness| (log scale)")
    ax[1].set_title("Raw feature |skewness| by dataset")
    ax[1].tick_params(axis="x", rotation=20)
    ax[1].grid(axis="y", alpha=0.3)

    sk_spam_raw, sk_spam_log = skew_by_ds["spambase"]
    ax[2].hist(sk_spam_raw, bins=20, alpha=0.6, color="#d62728", label=f"raw (max={sk_spam_raw.max():.1f})")
    ax[2].hist(sk_spam_log, bins=20, alpha=0.7, color="#4c78a8", label=f"log1p (max={sk_spam_log.max():.1f})")
    ax[2].set_xlabel("feature |skewness|")
    ax[2].set_ylabel("number of features")
    ax[2].set_title("Spambase skewness: raw vs log1p (D8)")
    ax[2].legend()
    ax[2].grid(alpha=0.3)

    fig.suptitle("Exploratory Data Analysis: Class Balance and Feature Skewness")
    fig.tight_layout()
    fig.savefig(FIG / "eda_fig1_distributions_and_skew.png", dpi=150)
    plt.close(fig)

    # Figure 2: Correlation matrices
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
    fig.subplots_adjust(wspace=0.55)
    for j, ds in enumerate(ds_keys):
        C, names = corr_mats[ds]
        if ds == "spambase":
            # Show the 15 features with highest max |r| to another feature for readability
            C_off = np.abs(C.copy())
            np.fill_diagonal(C_off, 0.0)
            top = np.argsort(-C_off.max(1))[:15]
            C_plot = C[np.ix_(top, top)]
            lbls = [names[t][:14] for t in top]
            title_extra = " (top-15 correlated)"
        else:
            C_plot = C
            lbls = [n[:14] for n in names]
            title_extra = f" ({len(names)}×{len(names)})"
        im = ax[j].imshow(C_plot, vmin=-1, vmax=1, cmap="coolwarm")
        ax[j].set_title(f"{DATASETS[ds][0]}{title_extra}", fontsize=10)
        if len(lbls) <= 15:
            ax[j].set_xticks(range(len(lbls)))
            ax[j].set_yticks(range(len(lbls)))
            ax[j].set_xticklabels(lbls, rotation=75, ha="right", fontsize=6.5)
            ax[j].set_yticklabels(lbls, fontsize=6.5)
        else:
            ax[j].set_xticks([])
            ax[j].set_yticks([])
    fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.8, label="Pearson r (training split)")
    fig.suptitle("Training-split feature correlations across datasets (near-duplicate structure for RQ5)")
    fig.savefig(FIG / "eda_fig2_correlations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("EDA finished; tables in", TAB, "figures in", FIG)


if __name__ == "__main__":
    main()
