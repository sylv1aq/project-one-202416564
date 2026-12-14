import argparse
import io
import re
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from benchmark import compute_metrics, fmt, median_time
from common import load_dataset
from features import DenseFeatures, TextFrameFeat, TfidfFeat
from tabular_models import LinearSVMRef, LogRegDense, TabMClf, TabPFNClf, XGB

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
MODELS_DIR = HERE / "models"

ALL_MODELS = ["linsvm_ref", "xgb_tfidf", "logreg_dense", "xgb_dense", "tabm", "tabpfn", "tabpfn_text"]


def detect_device(arg):
    if arg != "auto":
        return arg
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_specs(args, device, balanced):
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in wanted if m not in ALL_MODELS]
    if bad:
        raise SystemExit(f"LỖI: --models có tên không hợp lệ {bad}. Các tên hợp lệ: {ALL_MODELS}")
    common = dict(balanced=balanced, device=device)
    xgb_common = dict(balanced=balanced, device="cpu")
    specs = []
    for m in wanted:
        if m == "linsvm_ref":
            specs.append(dict(name="LinearSVM (TF-IDF)", kind="tfidf_full", slow=False,
                              make=lambda s: LinearSVMRef(seed=s, **common)))
        elif m == "xgb_tfidf":
            specs.append(dict(name="XGBoost (TF-IDF)", kind="tfidf_xgb", slow=False,
                              make=lambda s: XGB(seed=s, **xgb_common)))
        elif m == "logreg_dense":
            specs.append(dict(name="LogReg (dense)", kind="dense", slow=False,
                              make=lambda s: LogRegDense(seed=s, **common)))
        elif m == "xgb_dense":
            specs.append(dict(name="XGBoost (dense)", kind="dense", slow=False,
                              make=lambda s: XGB(seed=s, **xgb_common)))
        elif m == "tabm":
            specs.append(dict(name="TabM (dense)", kind="dense", slow=False,
                              make=lambda s: TabMClf(seed=s, epochs=args.tabm_epochs, **common)))
        elif m == "tabpfn":
            for v in args.tabpfn_versions.split(","):
                v = v.strip()
                specs.append(dict(name=f"TabPFN-{v} (dense)", kind="dense", slow=True,
                                  make=lambda s, v=v: TabPFNClf(version=v, seed=s, max_train=args.tabpfn_max_train, **common)))
        elif m == "tabpfn_text":
            for v in [x.strip() for x in args.tabpfn_text_versions.split(",") if x.strip()]:
                specs.append(dict(name=f"TabPFN-{v} (text gốc)", kind="textframe", slow=True,
                                  make=lambda s, v=v: TabPFNClf(version=v, seed=s, max_train=args.tabpfn_max_train,
                                                                native_text=True, **common)))
    return specs


def make_featurizer(kind, args, seed, meta_cols):
    if kind == "tfidf_full":
        return TfidfFeat(max_features=100000)
    if kind == "tfidf_xgb":
        return TfidfFeat(max_features=args.xgb_features)
    if kind == "dense":
        return DenseFeatures(svd_dim=args.svd_dim, seed=seed, meta_cols=meta_cols)
    if kind == "textframe":
        return TextFrameFeat(meta_cols=meta_cols)
    raise ValueError(kind)


def timed_scores(est, X, repeats):
    t0 = time.perf_counter()
    s = est.scores(X)
    ts = [time.perf_counter() - t0]
    for _ in range(repeats - 1):
        t0 = time.perf_counter()
        est.scores(X)
        ts.append(time.perf_counter() - t0)
    return s, float(np.median(ts))


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def run_one_seed(df, seed, args, specs, save, name, meta_cols, skip_models=False):
    train_df, tmp = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=seed)
    val_df, test_df = train_test_split(tmp, test_size=0.50, stratify=tmp["y"], random_state=seed)
    ytr, yva, yte = train_df["y"].to_numpy(), val_df["y"].to_numpy(), test_df["y"].to_numpy()
    n_test = len(test_df)
    print(f"\n[seed {seed}] train={len(train_df)}  val={len(val_df)}  test={n_test}")

    feats, X = {}, {}
    for kind in dict.fromkeys(s["kind"] for s in specs):
        f = make_featurizer(kind, args, seed, meta_cols)
        t0 = time.perf_counter()
        f.fit(train_df)
        fit_s = time.perf_counter() - t0
        Xtr, Xva, Xte = f.transform(train_df), f.transform(val_df), f.transform(test_df)
        feat_s = median_time(lambda: f.transform(test_df), repeats=2)
        feats[kind] = dict(f=f, fit_s=fit_s, test_s=feat_s)
        X[kind] = (Xtr, Xva, Xte)
        extra = f", SVD giữ {f.explained_:.1%} phương sai" if kind == "dense" else ""
        print(f"  đặc trưng '{kind}': {Xtr.shape[1]} cột, fit {fit_s:.1f}s{extra}")

    rng = np.random.default_rng(seed)
    rows, skipped = [], []
    for spec in ([] if skip_models else specs):
        kind, mname = spec["kind"], spec["name"]
        Xtr, Xva, Xte = X[kind]
        fobj = feats[kind]
        repeats = 1 if spec["slow"] else 3
        single_n = min(args.single_n_slow if spec["slow"] else args.single_n, n_test)
        try:
            est = spec["make"](seed)
            t0 = time.perf_counter()
            est.fit(Xtr, ytr, Xva, yva)
            fit_s = time.perf_counter() - t0

            sva = est.scores(Xva)
            ste, pred_s = timed_scores(est, Xte, repeats)
            val_m = compute_metrics(yva, est.predict(Xva), sva)
            test_m = compute_metrics(yte, est.predict(Xte), ste)

            single_idx = rng.choice(n_test, size=single_n, replace=False)
            singles = []
            for i in single_idx:
                t0 = time.perf_counter()
                x1 = fobj["f"].transform(test_df.iloc[[i]])
                est.scores(x1)
                singles.append(time.perf_counter() - t0)
            singles_ms = np.array(singles) * 1000
            if mname.startswith("TabPFN"):
                size_mb = float("nan")
            else:
                _buf = io.BytesIO()
                joblib.dump({"featurizer": fobj["f"], "model": est}, _buf)
                size_mb = _buf.tell() / 1e6
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            print(f"  [BỎ QUA] {mname}: {msg[:1500]}")
            if args.verbose_errors:
                traceback.print_exc()
            skipped.append((mname, msg))
            continue

        if save and not mname.startswith("TabPFN"):
            d = MODELS_DIR / name
            d.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {"featurizer": fobj["f"], "model": est, "model_name": mname, "dataset_name": name,
                 "seed": seed, "kind": kind},
                d / f"tab_{safe_name(mname)}.joblib",
            )

        row = {
            "seed": seed, "model": mname,
            "n_train": len(train_df), "n_train_used": int(getattr(est, "n_train_used_", len(train_df))),
            "n_val": len(val_df), "n_test": n_test, "n_features": int(Xtr.shape[1]),
            "feat_fit_s": fobj["fit_s"],
            "fit_s": fit_s,
            "train_total_s": fobj["fit_s"] + fit_s,
            "infer_batch_ms_per_review": (fobj["test_s"] + pred_s) / n_test * 1000,
            "feat_transform_ms_per_review": fobj["test_s"] / n_test * 1000,
            "classifier_predict_ms_per_review": pred_s / n_test * 1000,
            "single_review_ms_mean": float(singles_ms.mean()),
            "single_review_ms_p95": float(np.percentile(singles_ms, 95)),
            "size_mb": size_mb,
            "val_f1_fake": val_m["f1_fake"], "val_roc_auc": val_m["roc_auc"],
        }
        row.update(test_m)
        rows.append(row)
        print(
            f"  {mname:<26} F1(giả)={test_m['f1_fake']:.3f}  AUC={test_m['roc_auc']:.3f}  "
            f"train={fobj['fit_s'] + fit_s:.1f}s  dự đoán={row['infer_batch_ms_per_review']:.3f}ms/review  "
            f"1 review={singles_ms.mean():.1f}ms"
        )
    ctx = dict(train_df=train_df, test_df=test_df, val_df=val_df, feats=feats, X=X, ytr=ytr, yva=yva, yte=yte)
    return rows, skipped, ctx


def aggregate_and_save(all_rows, name):
    per_seed = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(exist_ok=True)
    per_seed.to_csv(OUT_DIR / f"{name}_tab_results_per_seed.csv", index=False)

    num_cols = [c for c in per_seed.columns if c not in ("seed", "model")]
    g = per_seed.groupby("model", sort=False)[num_cols]
    mean, std = g.mean(), g.std(ddof=0).fillna(0.0)
    summary = mean.add_suffix("_mean").join(std.add_suffix("_std")).reset_index()
    summary.to_csv(OUT_DIR / f"{name}_tab_results.csv", index=False)

    multi = per_seed["seed"].nunique() > 1
    cols = [
        ("Model", None, 0), ("F1 (giả)", "f1_fake", 3), ("Precision", "precision_fake", 3),
        ("Recall", "recall_fake", 3), ("ROC-AUC", "roc_auc", 3), ("PR-AUC", "pr_auc", 3),
        ("Train tổng (s)", "train_total_s", 1), ("Batch (ms/review)", "infer_batch_ms_per_review", 3),
        ("1 review (ms)", "single_review_ms_mean", 1), ("Size (MB)", "size_mb", 1),
    ]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for model in mean.index:
        cells = [model]
        for _, key, digits in cols[1:]:
            m, s = mean.loc[model, key], std.loc[model, key]
            cells.append("n/a" if pd.isna(m) else fmt(m, s, digits, multi))
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (OUT_DIR / f"{name}_tab_table.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"KẾT QUẢ TRÊN TẬP TEST – dataset '{name}' (mô hình dạng bảng)"
          + (f", trung bình ± độ lệch chuẩn trên {per_seed['seed'].nunique()} seed" if multi else ""))
    print("=" * 78)
    print(md)
    print(f"\nĐã lưu: {OUT_DIR / (name + '_tab_results.csv')}, {name}_tab_results_per_seed.csv, {name}_tab_table.md")


def run_scaling(specs, ctx, args, seed, name):
    sizes = [int(s) for s in args.scaling_sizes.split(",")]
    ytr, yva = ctx["ytr"], ctx["yva"]
    n_pred = min(1000, len(ctx["yte"]))
    rows = []
    print("\n[scaling] Đo thời gian theo số mẫu train (dự đoán đo trên 1000 review test, không tính bước tạo đặc trưng)")
    for spec in specs:
        Xtr, Xva, Xte = ctx["X"][spec["kind"]]
        Xte_s = Xte.iloc[:n_pred] if hasattr(Xte, "iloc") else Xte[:n_pred]
        for n in sizes + [len(ytr)]:
            if n > len(ytr) or (spec["slow"] and n > args.tabpfn_max_train):
                continue
            idx = np.random.RandomState(seed).permutation(len(ytr))[:n]
            Xs = Xtr.iloc[idx] if hasattr(Xtr, "iloc") else Xtr[idx]
            ys = ytr[idx]
            if len(np.unique(ys)) < 2:
                continue
            try:
                est = spec["make"](seed)
                t0 = time.perf_counter()
                est.fit(Xs, ys, Xva, yva)
                fit_s = time.perf_counter() - t0
                _, pred_s = timed_scores(est, Xte_s, 1)
            except Exception as e:
                print(f"  [BỎ QUA scaling] {spec['name']} n={n}: {type(e).__name__}: {str(e)[:200]}")
                break
            rows.append({"model": spec["name"], "n_train": n, "fit_s": fit_s,
                         "predict_ms_per_review": pred_s / n_pred * 1000})
            print(f"  {spec['name']:<26} n={n:<6} train={fit_s:7.2f}s  dự đoán={pred_s / n_pred * 1000:8.3f} ms/review")
    sc = pd.DataFrame(rows)
    if sc.empty:
        return
    OUT_DIR.mkdir(exist_ok=True)
    sc.to_csv(OUT_DIR / f"{name}_tab_scaling.csv", index=False)
    print("  Độ dốc log-log (≈1: tuyến tính theo số mẫu, ≈2: bậc hai, ≈0: gần như không phụ thuộc):")
    for mname, g in sc.groupby("model", sort=False):
        if len(g) >= 3:
            s_fit = np.polyfit(np.log(g["n_train"]), np.log(g["fit_s"].clip(lower=1e-4)), 1)[0]
            s_pred = np.polyfit(np.log(g["n_train"]), np.log(g["predict_ms_per_review"].clip(lower=1e-6)), 1)[0]
            print(f"    {mname:<26} train ≈ {s_fit:.2f}   dự đoán ≈ {s_pred:.2f}")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, col, title in [(axes[0], "fit_s", "Thời gian train (giây)"),
                               (axes[1], "predict_ms_per_review", "Thời gian dự đoán (ms/review)")]:
            for mname, g in sc.groupby("model", sort=False):
                ax.plot(g["n_train"], g[col], marker="o", label=mname)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Số review dùng để train")
            ax.set_title(title)
            ax.grid(True, which="both", alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{name}_tab_scaling.png", dpi=150)
        print(f"  Đã lưu biểu đồ: {OUT_DIR / (name + '_tab_scaling.png')}")
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--fake-values", default=None)
    ap.add_argument("--meta-cols", default=None, help="cột phụ làm đặc trưng, ví dụ rating,category")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--svd-dim", type=int, default=256)
    ap.add_argument("--xgb-features", type=int, default=20000, help="số cột TF-IDF cho XGBoost trên TF-IDF")
    ap.add_argument("--tabpfn-versions", default="v2.5,v3.5")
    ap.add_argument("--tabpfn-text-versions", default="v3.5")
    ap.add_argument("--tabpfn-max-train", type=int, default=10000, help="số mẫu train tối đa đưa cho TabPFN")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--tabm-epochs", type=int, default=60, help="số epoch tối đa của TabM (có dừng sớm)")
    ap.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    ap.add_argument("--single-n", type=int, default=200, help="số review đo độ trễ từng cái (mô hình nhanh)")
    ap.add_argument("--single-n-slow", type=int, default=10, help="như trên nhưng cho TabPFN")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--scaling", action="store_true", help="đo thời gian theo cỡ dữ liệu sau khi chạy xong")
    ap.add_argument("--scaling-only", action="store_true", help="chỉ đo thời gian theo cỡ dữ liệu, không chạy benchmark đầy đủ")
    ap.add_argument("--scaling-sizes", default="1000,2500,5000,10000")
    ap.add_argument("--verbose-errors", action="store_true", help="in traceback đầy đủ khi một mô hình lỗi")
    args = ap.parse_args()

    name = args.name or Path(args.data).stem.replace(" ", "_")
    fake_values = args.fake_values.split(",") if args.fake_values else None
    meta_cols = [c.strip() for c in args.meta_cols.split(",")] if args.meta_cols else None
    seeds = [int(s) for s in args.seeds.split(",")]
    device = detect_device(args.device)
    balanced = args.class_weight == "balanced"
    print(f"Thiết bị: {device}")

    try:
        df, info = load_dataset(args.data, args.text_col, args.label_col, fake_values,
                                args.keep_duplicates, args.max_rows, seeds[0], meta_cols=meta_cols)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"\nLỖI: {e}")

    specs = build_specs(args, device, balanced)
    if args.scaling_only:
        _, _, ctx0 = run_one_seed(df, seeds[0], args, specs, save=False, name=name, meta_cols=meta_cols, skip_models=True)
        run_scaling(specs, ctx0, args, seeds[0], name)
        return
    all_rows, all_skipped, ctx0 = [], [], None
    for i, seed in enumerate(seeds):
        rows, skipped, ctx = run_one_seed(df, seed, args, specs, save=(i == 0), name=name, meta_cols=meta_cols)
        all_rows += rows
        all_skipped += skipped
        if i == 0:
            ctx0 = ctx
    if not all_rows:
        raise SystemExit("LỖI: không mô hình nào chạy được. Xem các dòng [BỎ QUA] ở trên.")
    aggregate_and_save(all_rows, name)
    if all_skipped:
        print("\nCÁC MÔ HÌNH BỊ BỎ QUA (không có trong bảng):")
        for m, msg in dict(all_skipped).items():
            print(f"  - {m}: {msg[:300]}")
    if args.scaling:
        run_scaling([s for s in specs if s["name"] not in dict(all_skipped)], ctx0, args, seeds[0], name)
    print(f"\nMô hình đã lưu trong: {MODELS_DIR / name}")


if __name__ == "__main__":
    main()
