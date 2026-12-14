import argparse
from pathlib import Path

import pandas as pd

from common import load_dataset, read_table

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="đường dẫn file CSV")
    ap.add_argument("--name", default=None, help="tên ngắn của dataset (dùng đặt tên file kết quả)")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--fake-values", default=None, help="các giá trị nhãn coi là giả, cách nhau bằng dấu phẩy")
    ap.add_argument("--keep-duplicates", action="store_true")
    args = ap.parse_args()

    name = args.name or Path(args.data).stem.replace(" ", "_")
    fake_values = [v for v in args.fake_values.split(",")] if args.fake_values else None

    try:
        raw = read_table(args.data)
    except FileNotFoundError:
        raise SystemExit(f"\nLỖI: không tìm thấy file '{args.data}'. Kiểm tra lại đường dẫn --data.")
    print("=== 5 dòng đầu của file gốc ===")
    with pd.option_context("display.max_colwidth", 60, "display.width", 250, "display.max_columns", None):
        print(raw.head())
    print()

    try:
        df, info = load_dataset(
            args.data, args.text_col, args.label_col, fake_values, args.keep_duplicates
        )
    except ValueError as e:
        raise SystemExit(f"\nLỖI: {e}")

    df["n_words"] = df["text"].str.split().str.len()
    print("\n=== Phân phối nhãn ===")
    counts = df["y"].value_counts().sort_index()
    print(f"  Thật (0): {counts.get(0, 0)}   Giả (1): {counts.get(1, 0)}   "
          f"Tỉ lệ giả: {counts.get(1, 0) / len(df):.1%}")

    print("\n=== Độ dài review (số từ) theo nhãn ===")
    print(df.groupby("y")["n_words"].describe().round(1).to_string())

    print("\n=== Ví dụ review (mỗi lớp 3 cái) ===")
    for label, title in [(0, "THẬT"), (1, "GIẢ")]:
        print(f"-- {title} --")
        for t in df[df["y"] == label]["text"].sample(min(3, int((df["y"] == label).sum())), random_state=1):
            print("  *", t[:200].replace("\n", " "))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        OUT_DIR.mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].bar(["Thật (0)", "Giả (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["#4C78A8", "#E45756"])
        axes[0].set_title("Phân phối nhãn")
        axes[0].set_ylabel("Số review")
        cap = df["n_words"].quantile(0.99)
        for label, color, lab in [(0, "#4C78A8", "Thật"), (1, "#E45756", "Giả")]:
            axes[1].hist(df[df["y"] == label]["n_words"].clip(upper=cap), bins=40, alpha=0.6, color=color, label=lab)
        axes[1].set_title("Độ dài review (số từ)")
        axes[1].set_xlabel("Số từ")
        axes[1].legend()
        fig.tight_layout()
        out = OUT_DIR / f"{name}_eda.png"
        fig.savefig(out, dpi=150)
        print(f"\nĐã lưu biểu đồ: {out}")
    except ImportError:
        print("\n(Chưa cài matplotlib nên bỏ qua biểu đồ: pip install matplotlib)")


if __name__ == "__main__":
    main()
