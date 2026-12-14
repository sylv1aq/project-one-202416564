from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

FAKE_TOKENS = {
    "cg", "fake", "spam", "1", "true", "deceptive", "fraud", "yes",
    "computer-generated", "computer generated", "machine",
}
GENUINE_TOKENS = {
    "or", "real", "genuine", "original", "truthful", "ham", "0", "false",
    "no", "no-spam", "no_spam", "nospam", "non-spam", "not spam", "not_spam",
}
LABEL_NAME_HINTS = ["label", "spam", "class", "target", "fake"]


def _norm(v) -> str:
    s = str(v).strip().lower()
    try:
        f = float(s)
        if f == int(f):
            s = str(int(f))
    except ValueError:
        pass
    return s


def read_table(path: str) -> pd.DataFrame:
    kwargs = dict(encoding="utf-8-sig", encoding_errors="replace")
    if str(path).lower().endswith(".tsv"):
        return pd.read_csv(path, sep="\t", **kwargs)
    return pd.read_csv(path, **kwargs)


def guess_text_col(df: pd.DataFrame) -> str:
    best, best_len = None, -1.0
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object:
            avg = df[c].astype(str).str.len().mean()
            if avg > best_len:
                best, best_len = c, avg
    if best is None:
        raise ValueError("Không tìm thấy cột văn bản. Hãy chỉ rõ bằng --text-col.")
    return best


def guess_label_col(df: pd.DataFrame, text_col: str) -> str:
    cands = []
    for c in df.columns:
        if c == text_col:
            continue
        n = df[c].nunique(dropna=True)
        if 2 <= n <= 12:
            cands.append((c, n))
    if not cands:
        raise ValueError("Không tìm thấy cột nhãn. Hãy chỉ rõ bằng --label-col.")

    def rank(item):
        name, n = str(item[0]).lower(), item[1]
        if name == "label":
            return (0, n)
        if any(h in name for h in LABEL_NAME_HINTS):
            return (1, n)
        return (2, n)

    return sorted(cands, key=rank)[0][0]


def binarize_labels(series: pd.Series, fake_values=None):
    norm = series.map(_norm)
    uniq = sorted(set(norm.dropna()))

    if fake_values:
        fake = {_norm(v) for v in fake_values}
        unknown = fake - set(uniq)
        if unknown:
            raise ValueError(
                f"--fake-values chứa giá trị không có trong cột nhãn: {sorted(unknown)}. "
                f"Các giá trị thật sự có: {uniq}"
            )
    else:
        fake = {u for u in uniq if u in FAKE_TOKENS or u.startswith("spam")}
        unclear = [
            u for u in uniq
            if u not in fake and u not in GENUINE_TOKENS and not u.startswith("no")
        ]
        if not fake or unclear:
            raise ValueError(
                "Không tự suy ra được nhãn nào là 'giả'. "
                f"Các giá trị trong cột nhãn: {uniq}. "
                "Hãy chạy lại với --fake-values, ví dụ --fake-values CG hoặc --fake-values 1,2,3"
            )

    y = norm.isin(fake).astype(int)
    mapping = {u: int(u in fake) for u in uniq}
    return y, mapping


def load_dataset(
    path: str,
    text_col: str | None = None,
    label_col: str | None = None,
    fake_values: list[str] | None = None,
    keep_duplicates: bool = False,
    max_rows: int | None = None,
    seed: int = 42,
    verbose: bool = True,
    meta_cols: list[str] | None = None,
):
    raw = read_table(path)
    if verbose:
        print(f"Đọc file: {path}")
        print(f"  Kích thước gốc: {raw.shape[0]} dòng x {raw.shape[1]} cột")
        print("  Các cột (tên | số giá trị khác nhau | số ô trống):")
        for c in raw.columns:
            print(f"    - {c} | {raw[c].nunique(dropna=True)} | {int(raw[c].isna().sum())}")

    text_col = text_col or guess_text_col(raw)
    label_col = label_col or guess_label_col(raw, text_col)
    if text_col not in raw.columns or label_col not in raw.columns:
        raise ValueError(f"Không thấy cột '{text_col}' hoặc '{label_col}' trong file.")
    if verbose:
        print(f"  => Dùng cột văn bản: '{text_col}', cột nhãn: '{label_col}'")

    meta_cols = [c for c in (meta_cols or []) if c not in (text_col, label_col)]
    missing = [c for c in meta_cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Không thấy cột phụ {missing} trong file. Các cột có: {list(raw.columns)}")
    df = raw[[text_col, label_col] + meta_cols].rename(
        columns={text_col: "text", label_col: "label_raw", **{c: f"meta_{c}" for c in meta_cols}}
    )
    if verbose and meta_cols:
        print(f"  Cột phụ dùng làm đặc trưng dạng bảng: {meta_cols}")
    n_raw = len(df)
    df = df.dropna(subset=["text", "label_raw"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    n_after_na = len(df)

    n_dup = 0
    if not keep_duplicates:
        before = len(df)
        df = df.drop_duplicates(subset=["text"], keep="first")
        n_dup = before - len(df)

    df["y"], mapping = binarize_labels(df["label_raw"], fake_values)
    df = df.drop(columns=["label_raw"]).reset_index(drop=True)

    if df["y"].nunique() < 2:
        raise ValueError("Sau khi đổi nhãn chỉ còn 1 lớp. Kiểm tra lại --fake-values.")

    if max_rows and max_rows < len(df):
        df, _ = train_test_split(df, train_size=max_rows, stratify=df["y"], random_state=seed)
        df = df.reset_index(drop=True)

    info = {
        "text_col": text_col,
        "label_col": label_col,
        "n_raw": n_raw,
        "n_after_dropna": n_after_na,
        "n_duplicates_removed": n_dup,
        "n_final": len(df),
        "label_mapping": mapping,
    }
    if verbose:
        print(f"  Nhãn gốc -> 0 (thật) / 1 (giả): {mapping}")
        print(f"  Bỏ ô trống: {n_raw - n_after_na} dòng; bỏ review trùng nội dung: {n_dup} dòng")
        n_fake = int(df["y"].sum())
        print(f"  Sau làm sạch: {len(df)} review, trong đó giả = {n_fake} ({n_fake / len(df):.1%})")
        if set(mapping) == {"0", "1"}:
            print("  CHÚ Ý: nhãn gốc là 0/1, script mặc định 1 = giả. Hãy tự kiểm tra lại ý nghĩa nhãn.")
    return df, info
