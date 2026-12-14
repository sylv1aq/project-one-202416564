import argparse

import pandas as pd

from inference import OUT_DIR, discover_models, explain, is_probability, load_bundle, predict_one

EXAMPLES = {
    "gpt2": [
        "I bought this for my daughter and she loves it. The colors are great and it arrived within a week.",
        "This product is excellent and I highly recommend it to everyone. It is the best purchase I have ever made.",
    ],
    "vi": [
        "Sản phẩm dùng ổn, giao hàng nhanh, đóng gói cẩn thận. Shop tư vấn nhiệt tình.",
        "Chưa dùng nhưng cứ đánh giá 5 sao để nhận xu nhé mọi người https://shopee.vn",
    ],
}


def verdict_text(p: float) -> str:
    return "Nghi là GIẢ" if p >= 0.5 else "Có vẻ THẬT"


def analyze(dataset: str, model_name: str, text: str, compare: bool):
    empty = pd.DataFrame()
    if not text or not text.strip():
        return None, "Hãy nhập nội dung review.", empty, empty
    models = discover_models().get(dataset, {})
    if model_name not in models:
        return None, "Chưa chọn mô hình hợp lệ.", empty, empty
    bundle = load_bundle(models[model_name])
    pred, p, ms, X = predict_one(bundle, text)
    note = "" if is_probability(bundle) else "  \n*Mô hình này không xuất xác suất; điểm hiển thị là sigmoid của điểm quyết định, chưa hiệu chuẩn.*"
    summary = f"**{verdict_text(p)}** — điểm 'giả' {p:.1%} — độ trễ {ms:.2f} ms (gồm tạo đặc trưng + dự đoán){note}"

    fake_df, _ = explain(bundle, X)
    words = fake_df if fake_df is not None else empty

    table = empty
    if compare:
        rows = []
        for mname, path in models.items():
            pr, pp, ml, _ = predict_one(load_bundle(path), text)
            rows.append({"Mô hình": mname, "Kết luận": "GIẢ" if pr else "THẬT",
                         "Điểm giả": f"{pp:.1%}", "Độ trễ (ms)": round(ml, 2)})
        table = pd.DataFrame(rows)
    return {"GIẢ": p, "THẬT": 1 - p}, summary, table, words


def build_ui():
    import gradio as gr

    datasets = discover_models()
    if not datasets:
        raise SystemExit("Chưa có mô hình nào trong models/. Hãy chạy benchmark.py / benchmark_tabular.py trước.")
    ds_names = list(datasets)

    def update_models(ds):
        names = list(datasets.get(ds, {}))
        return gr.Dropdown(choices=names, value=names[0] if names else None)

    with gr.Blocks(title="Phát hiện review giả") as demo:
        gr.Markdown("# Phát hiện review giả\nDemo PRJ1: so sánh TF-IDF + mô hình tuyến tính với XGBoost / TabM trên đặc trưng dạng bảng. "
                    "Mỗi dataset có bộ mô hình riêng (mô hình tiếng Anh không dùng được cho tiếng Việt và ngược lại).")
        with gr.Row():
            ds = gr.Dropdown(ds_names, value=ds_names[0], label="Dataset")
            model = gr.Dropdown(list(datasets[ds_names[0]]), value=list(datasets[ds_names[0]])[0], label="Mô hình")
        ds.change(update_models, ds, model)
        text = gr.Textbox(lines=5, label="Nhập review cần kiểm tra")
        compare = gr.Checkbox(label="So sánh tất cả mô hình trên review này", value=True)
        btn = gr.Button("Phân tích", variant="primary")
        label = gr.Label(label="Xác suất", num_top_classes=2)
        summary = gr.Markdown()
        table = gr.Dataframe(label="So sánh các mô hình")
        words = gr.Dataframe(label="Từ/cụm từ đẩy về GIẢ (chỉ với mô hình tuyến tính)")
        btn.click(analyze, [ds, model, text, compare], [label, summary, table, words])
        examples = [[ex] for name, exs in EXAMPLES.items() if name in datasets for ex in exs]
        if examples:
            gr.Examples(examples, inputs=[text], label="Ví dụ")
        for fname, title in [(f"{n}_all_models.md", n) for n in ds_names]:
            f = OUT_DIR / fname
            if f.exists():
                with gr.Accordion(f"Bảng kết quả benchmark: {title}", open=False):
                    gr.Markdown(f.read_text(encoding="utf-8"))
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="tạo link công khai tạm thời (dùng trong Colab)")
    args = ap.parse_args()
    build_ui().launch(share=args.share)
