import argparse
import io
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from common import load_dataset

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
MODELS_DIR = HERE / "models"


def make_models(class_weight):
    return {
        "LogReg": LogisticRegression(max_iter=1000, class_weight=class_weight),
        "LinearSVM": LinearSVC(class_weight=class_weight, dual="auto"),
        "NaiveBayes": MultinomialNB(),
    }


def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(y_true, y_pred, scores):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": float(p[0]),
        "recall_fake": float(r[0]),
        "f1_fake": float(f1[0]),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def median_time(fn, repeats=3):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def run_one_seed(df, seed, args, save, name):
    train_df, tmp = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=seed)
    val_df, test_df = train_test_split(tmp, test_size=0.50, stratify=tmp["y"], random_state=seed)
    print(f"\n[seed {seed}] train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, args.ngram_max),
        min_df=2,
        max_features=args.max_features,
        sublinear_tf=True,
    )
    t0 = time.perf_counter()
    Xtr = vec.fit_transform(train_df["text"])
    tfidf_fit_s = time.perf_counter() - t0
    Xva = vec.transform(val_df["text"])
    Xte = vec.transform(test_df["text"])
    ytr, yva, yte = train_df["y"].to_numpy(), val_df["y"].to_numpy(), test_df["y"].to_numpy()
    print(f"  TF-IDF: {Xtr.shape[1]} đặc trưng, fit mất {tfidf_fit_s:.2f}s")

    test_texts = test_df["text"].tolist()
    n_test = len(test_texts)
    rng = np.random.default_rng(seed)
    single_idx = rng.choice(n_test, size=min(200, n_test), replace=False)

    class_weight = None if args.class_weight == "none" else "balanced"
    rows = []
    for mname, model in make_models(class_weight).items():
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0

        val_m = compute_metrics(yva, model.predict(Xva), get_scores(model, Xva))
        test_m = compute_metrics(yte, model.predict(Xte), get_scores(model, Xte))

        tf_s = median_time(lambda: vec.transform(test_texts))
        Xt = vec.transform(test_texts)
        pred_s = median_time(lambda: model.predict(Xt))
        singles = []
        for i in single_idx:
            t0 = time.perf_counter()
            x = vec.transform([test_texts[i]])
            model.predict(x)
            singles.append(time.perf_counter() - t0)
        singles_ms = np.array(singles) * 1000

        bundle = {
            "vectorizer": vec,
            "model": model,
            "model_name": mname,
            "dataset_name": name,
            "seed": seed,
        }
        buf = io.BytesIO()
        joblib.dump(bundle, buf)
        size_mb = buf.tell() / 1e6
        if save:
            d = MODELS_DIR / name
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{mname}.joblib").write_bytes(buf.getvalue())

        row = {
            "seed": seed,
            "model": mname,
            "n_train": len(train_df), "n_val": len(val_df), "n_test": n_test,
            "n_features": int(Xtr.shape[1]),
            "tfidf_fit_s": tfidf_fit_s,
            "fit_s": fit_s,
            "infer_batch_ms_per_review": (tf_s + pred_s) / n_test * 1000,
            "tfidf_transform_ms_per_review": tf_s / n_test * 1000,
            "classifier_predict_ms_per_review": pred_s / n_test * 1000,
            "single_review_ms_mean": float(singles_ms.mean()),
            "single_review_ms_p95": float(np.percentile(singles_ms, 95)),
            "size_mb": size_mb,
            "val_f1_fake": val_m["f1_fake"],
            "val_roc_auc": val_m["roc_auc"],
        }
        row.update(test_m)
        rows.append(row)
        print(
            f"  {mname:<11} F1(giả)={test_m['f1_fake']:.3f}  AUC={test_m['roc_auc']:.3f}  "
            f"train={fit_s:.2f}s  1 review={singles_ms.mean():.2f}ms  size={size_mb:.1f}MB"
        )
        print(f"              ma trận nhầm lẫn [[TN FP],[FN TP]] = [[{test_m['tn']} {test_m['fp']}],[{test_m['fn']} {test_m['tp']}]]")

        if save and mname == "LogReg":
            write_top_words(vec, model, name)

    ctx = {"Xtr": Xtr, "ytr": ytr}
    return rows, ctx


def write_top_words(vec, model, name, k=25):
    names = vec.get_feature_names_out()
    coef = model.coef_[0]
    order = np.argsort(coef)
    lines = ["TOP TỪ/CỤM TỪ ĐẨY VỀ 'GIẢ' (hệ số dương lớn nhất):"]
    lines += [f"  {names[i]:<30} {coef[i]:+.3f}" for i in order[::-1][:k]]
    lines += ["", "TOP TỪ/CỤM TỪ ĐẨY VỀ 'THẬT' (hệ số âm lớn nhất):"]
    lines += [f"  {names[i]:<30} {coef[i]:+.3f}" for i in order[:k]]
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"{name}_top_words.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Đã lưu từ khóa nổi bật: {path}")


def run_scaling(Xtr, ytr, args, seed, name):
    fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    perm = np.random.RandomState(seed).permutation(Xtr.shape[0])
    class_weight = None if args.class_weight == "none" else "balanced"
    rows = []
    print("\n[scaling] Đo thời gian train theo số mẫu (mỗi điểm lấy lần nhanh nhất trong 2 lần chạy)")
    for f in fracs:
        n = int(len(perm) * f)
        idx = perm[:n]
        Xs, ys = Xtr[idx], ytr[idx]
        for mname in make_models(class_weight):
            best = None
            for _ in range(2):
                model = make_models(class_weight)[mname]
                t0 = time.perf_counter()
                model.fit(Xs, ys)
                t = time.perf_counter() - t0
                best = t if best is None else min(best, t)
            rows.append({"model": mname, "frac": f, "n_train": n, "fit_s": best})
    sc = pd.DataFrame(rows)
    OUT_DIR.mkdir(exist_ok=True)
    sc.to_csv(OUT_DIR / f"{name}_scaling.csv", index=False)

    print("  Độ dốc log-log của (thời gian train) theo (số mẫu):")
    print("  (≈1 nghĩa là thời gian tăng gần tuyến tính theo số mẫu, ≈2 là bậc hai)")
    for mname, g in sc.groupby("model"):
        slope = np.polyfit(np.log(g["n_train"]), np.log(g["fit_s"]), 1)[0]
        print(f"    {mname:<11} độ dốc ≈ {slope:.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for mname, g in sc.groupby("model"):
            ax.plot(g["n_train"], g["fit_s"], marker="o", label=mname)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Số review dùng để train")
        ax.set_ylabel("Thời gian train (giây)")
        ax.set_title("Thời gian train theo kích thước dữ liệu")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{name}_scaling.png", dpi=150)
        print(f"  Đã lưu biểu đồ: {OUT_DIR / (name + '_scaling.png')}")
    except ImportError:
        pass


def fmt(mean, std, digits, multi):
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if multi else f"{mean:.{digits}f}"


def aggregate_and_save(all_rows, name):
    per_seed = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(exist_ok=True)
    per_seed.to_csv(OUT_DIR / f"{name}_results_per_seed.csv", index=False)

    num_cols = [c for c in per_seed.columns if c not in ("seed", "model")]
    g = per_seed.groupby("model", sort=False)[num_cols]
    mean, std = g.mean(), g.std(ddof=0).fillna(0.0)
    summary = mean.add_suffix("_mean").join(std.add_suffix("_std")).reset_index()
    summary.to_csv(OUT_DIR / f"{name}_results.csv", index=False)

    multi = per_seed["seed"].nunique() > 1
    cols = [
        ("Model", None, 0),
        ("F1 (giả)", "f1_fake", 3),
        ("Precision", "precision_fake", 3),
        ("Recall", "recall_fake", 3),
        ("ROC-AUC", "roc_auc", 3),
        ("PR-AUC", "pr_auc", 3),
        ("Train (s)", "fit_s", 2),
        ("Batch (ms/review)", "infer_batch_ms_per_review", 3),
        ("1 review (ms)", "single_review_ms_mean", 2),
        ("Size (MB)", "size_mb", 1),
    ]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for model in mean.index:
        cells = [model]
        for _, key, digits in cols[1:]:
            cells.append(fmt(mean.loc[model, key], std.loc[model, key], digits, multi))
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (OUT_DIR / f"{name}_table.md").write_text(md + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"KẾT QUẢ TRÊN TẬP TEST – dataset '{name}'" + (f" (trung bình ± độ lệch chuẩn trên {per_seed['seed'].nunique()} seed)" if multi else ""))
    print("=" * 78)
    print(md)
    print(f"\nĐã lưu: {OUT_DIR / (name + '_results.csv')}, {name}_results_per_seed.csv, {name}_table.md")
    print("Bảng markdown ở trên có thể chép thẳng vào slide.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="đường dẫn file CSV")
    ap.add_argument("--name", default=None, help="tên ngắn của dataset, ví dụ gpt2 hoặc vi")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--fake-values", default=None, help="giá trị nhãn coi là giả, cách nhau bằng dấu phẩy, ví dụ CG hoặc SPAM")
    ap.add_argument("--seeds", default="42", help="danh sách seed, ví dụ 42,43,44 (nhiều seed => có ± độ lệch chuẩn)")
    ap.add_argument("--max-features", type=int, default=100000, help="số đặc trưng TF-IDF tối đa")
    ap.add_argument("--ngram-max", type=int, default=2, help="1 = chỉ từ đơn, 2 = từ đơn + cặp từ")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--max-rows", type=int, default=None, help="chỉ dùng N review (để chạy thử cho nhanh)")
    ap.add_argument("--keep-duplicates", action="store_true", help="không loại review trùng nội dung")
    ap.add_argument("--scaling", action="store_true", help="đo thời gian train theo kích thước dữ liệu")
    args = ap.parse_args()

    name = args.name or Path(args.data).stem.replace(" ", "_")
    fake_values = args.fake_values.split(",") if args.fake_values else None
    seeds = [int(s) for s in args.seeds.split(",")]

    try:
        df, info = load_dataset(
            args.data, args.text_col, args.label_col, fake_values,
            args.keep_duplicates, args.max_rows, seeds[0],
        )
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"\nLỖI: {e}")

    all_rows, ctx0 = [], None
    for i, seed in enumerate(seeds):
        rows, ctx = run_one_seed(df, seed, args, save=(i == 0), name=name)
        all_rows += rows
        if i == 0:
            ctx0 = ctx

    aggregate_and_save(all_rows, name)
    if args.scaling:
        run_scaling(ctx0["Xtr"], ctx0["ytr"], args, seeds[0], name)
    print(f"\nMô hình đã lưu trong: {MODELS_DIR / name}")


if __name__ == "__main__":
    main()
