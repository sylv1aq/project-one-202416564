"""Đổi outputs/<name>_all_models.csv (do make_summary.py tạo) thành bảng LaTeX report/tables/<name>_all.tex.

Cách chạy (từ thư mục prj1):   python report/csv2tex.py gpt2 vi
Sau đó biên dịch lại main.tex. Các hình: chép outputs/*.png vào report/figs/ (xem lệnh trong main.tex).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tables"


def esc(s: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_")]:
        s = s.replace(a, b)
    return s


def num(x, d):
    if pd.isna(x):
        return "--"
    if abs(x) >= 1000:  # 24060.7 -> 24\,061
        return f"{x:,.0f}".replace(",", r"\,")
    return f"{x:.{d}f}".replace(".", "{,}")  # dấu phẩy thập phân kiểu Việt


def build(name: str) -> str:
    df = pd.read_csv(ROOT / "outputs" / f"{name}_all_models.csv")
    best_f1, best_auc = df["f1_fake_mean"].max(), df["roc_auc_mean"].max()
    lines = [r"\begin{tabular}{lccccccrrr}", r"\toprule",
             r"Mô hình & F1 (giả) & Prec. & Recall & ROC-AUC & PR-AUC & Train (s) & Batch (ms) & 1 review (ms) & Size (MB) \\",
             r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["group"] != prev:
            lines.append(r"\midrule")
        prev = r["group"]
        f1 = num(r["f1_fake_mean"], 3)
        if pd.notna(r.get("seeds")) and r["seeds"] > 1:
            f1 += r"{\scriptsize$\pm$" + num(r["f1_fake_std"], 3) + "}"
        if r["f1_fake_mean"] == best_f1:
            f1 = rf"\textbf{{{f1}}}"
        auc = num(r["roc_auc_mean"], 3)
        if r["roc_auc_mean"] == best_auc:
            auc = rf"\textbf{{{auc}}}"
        seeds = "" if pd.isna(r.get("seeds")) else rf"$^{{{int(r['seeds'])}}}$"
        lines.append(" & ".join([esc(r["model"]) + seeds, f1, num(r["precision_fake_mean"], 3), num(r["recall_fake_mean"], 3),
                                 auc, num(r["pr_auc_mean"], 3), num(r["train_total_s_mean"], 1),
                                 num(r["infer_batch_ms_per_review_mean"], 3), num(r["single_review_ms_mean_mean"], 1), num(r["size_mb_mean"], 1)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    names = sys.argv[1:] or ["gpt2", "vi"]
    OUT.mkdir(exist_ok=True)
    for n in names:
        (OUT / f"{n}_all.tex").write_text(build(n), encoding="utf-8")
        print("đã ghi", OUT / f"{n}_all.tex")
