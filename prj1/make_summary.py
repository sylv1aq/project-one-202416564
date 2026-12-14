import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent / "outputs"

RENAME_PART1 = {"LogReg": "LogReg (TF-IDF)", "LinearSVM": "LinearSVM (TF-IDF)", "NaiveBayes": "NaiveBayes (TF-IDF)"}
GROUPS = [
    ("TF-IDF", "Tuyến tính / Bayes trên TF-IDF"),
    ("XGBoost", "Cây tăng cường"),
    ("TabM", "Mạng nơ-ron cho dữ liệu bảng"),
    ("TabPFN", "Mô hình nền cho dữ liệu bảng"),
    ("LogReg (dense)", "Tuyến tính trên đặc trưng bảng"),
]


def group_of(model: str) -> str:
    if model.startswith("XGBoost"):
        return "XGBoost"
    if model.startswith("TabM"):
        return "TabM"
    if model.startswith("TabPFN"):
        return "TabPFN"
    if "dense" in model:
        return "LogReg (dense)"
    return "TF-IDF"


def load_part(prefix: str, part: str, rename=None):
    summ = OUT_DIR / f"{prefix}_results.csv"
    seeds = OUT_DIR / f"{prefix}_results_per_seed.csv"
    if not summ.exists():
        return None
    df = pd.read_csv(summ)
    n_seeds = pd.read_csv(seeds).groupby("model")["seed"].nunique() if seeds.exists() else None
    if "train_total_s_mean" not in df.columns:
        df["train_total_s_mean"] = df["tfidf_fit_s_mean"] + df["fit_s_mean"]
        df["train_total_s_std"] = np.sqrt(df["tfidf_fit_s_std"] ** 2 + df["fit_s_std"] ** 2)
    if rename:
        df["model"] = df["model"].replace(rename)
    df["seeds"] = df["model"].map(n_seeds.rename(lambda m: rename.get(m, m) if rename else m)) if n_seeds is not None else np.nan
    df["part"] = part
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    n = args.name

    parts = [
        load_part(n, "1", RENAME_PART1),
        load_part(f"{n}_tab", "2"),
        load_part(f"{n}_pfn_tab", "2-TabPFN"),
    ]
    parts = [p for p in parts if p is not None]
    if not parts:
        raise SystemExit(f"LỖI: chưa có file kết quả nào cho '{n}' trong {OUT_DIR}")
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("part", kind="stable").drop_duplicates("model", keep="first")
    df["group"] = df["model"].map(group_of)
    order = {g: i for i, (g, _) in enumerate(GROUPS)}
    df = df.sort_values(["group", "f1_fake_mean"], key=lambda s: s.map(order) if s.name == "group" else -s, kind="stable")

    keep = ["model", "group", "seeds", "f1_fake_mean", "f1_fake_std", "precision_fake_mean", "recall_fake_mean",
            "roc_auc_mean", "pr_auc_mean", "mcc_mean", "train_total_s_mean", "infer_batch_ms_per_review_mean",
            "single_review_ms_mean_mean", "size_mb_mean"]
    out = df[[c for c in keep if c in df.columns]]
    out.to_csv(OUT_DIR / f"{n}_all_models.csv", index=False)

    def f(x, d):
        return "n/a" if pd.isna(x) else f"{x:.{d}f}"

    lines = ["| Mô hình | Số seed | F1 (giả) | Precision | Recall | ROC-AUC | PR-AUC | Train tổng (s) | Batch (ms/review) | 1 review (ms) | Size (MB) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in out.iterrows():
        f1 = f"{r.f1_fake_mean:.3f} ± {r.f1_fake_std:.3f}" if r.get("seeds", 1) and r.get("seeds", 1) > 1 else f"{r.f1_fake_mean:.3f}"
        lines.append("| " + " | ".join([
            r.model, f(r.get("seeds"), 0), f1, f(r.precision_fake_mean, 3), f(r.recall_fake_mean, 3),
            f(r.roc_auc_mean, 3), f(r.pr_auc_mean, 3), f(r.train_total_s_mean, 1),
            f(r.infer_batch_ms_per_review_mean, 3), f(r.single_review_ms_mean_mean, 1), f(r.size_mb_mean, 1)]) + " |")
    md = "\n".join(lines)
    (OUT_DIR / f"{n}_all_models.md").write_text(md + "\n", encoding="utf-8")
    print(md)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        colors = {g: c for (g, _), c in zip(GROUPS, ["#0B6B74", "#9A430B", "#5B4B8A", "#2E7D32", "#777777"])}
        ax = axes[0]
        o = out.iloc[::-1]
        ax.barh(o["model"], o["f1_fake_mean"], color=[colors[g] for g in o["group"]],
                xerr=o["f1_fake_std"].where(o["seeds"] > 1, 0) if "seeds" in o else None, capsize=2)
        ax.set_xlabel("F1 của lớp giả (test)")
        ax.set_xlim(max(0, out["f1_fake_mean"].min() - 0.1), min(1.0, out["f1_fake_mean"].max() + 0.05))
        ax.grid(axis="x", alpha=0.3)
        ax = axes[1]
        for _, r in out.iterrows():
            ax.scatter(r["single_review_ms_mean_mean"], r["f1_fake_mean"], s=70, color=colors[r["group"]])
            ax.annotate(r["model"], (r["single_review_ms_mean_mean"], r["f1_fake_mean"]), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("Độ trễ dự đoán 1 review (ms, log)")
        ax.set_ylabel("F1 của lớp giả")
        ax.set_title("Độ chính xác so với chi phí")
        ax.grid(True, which="both", alpha=0.3)
        fig.suptitle(f"Dataset: {n}")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{n}_all_models.png", dpi=150)
        print(f"\nĐã lưu: {n}_all_models.csv / .md / .png trong {OUT_DIR}")
    except ImportError:
        print("\n(Thiếu matplotlib nên bỏ qua biểu đồ)")


if __name__ == "__main__":
    main()
