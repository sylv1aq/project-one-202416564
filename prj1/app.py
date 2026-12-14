import pandas as pd
import streamlit as st

from inference import OUT_DIR, discover_models, explain, is_probability, load_bundle, predict_one

st.set_page_config(page_title="Phát hiện review giả", layout="wide")

datasets = discover_models()
st.title("Phát hiện review giả")
st.caption("Demo cho PRJ1: TF-IDF + mô hình tuyến tính, và XGBoost / TabM trên đặc trưng dạng bảng")

if not datasets:
    st.error("Chưa có mô hình nào. Hãy chạy benchmark.py trước (xem hướng dẫn), rồi mở lại app.")
    st.stop()

ds = st.sidebar.selectbox("Dataset", list(datasets))
model_name = st.sidebar.selectbox("Mô hình", list(datasets[ds]))
st.sidebar.caption("Mỗi dataset có bộ mô hình riêng. Mô hình tiếng Anh không dùng được cho review tiếng Việt và ngược lại.")

tab_demo, tab_results, tab_about = st.tabs(["Kiểm tra review", "Kết quả benchmark", "Giới thiệu"])

with tab_demo:
    text = st.text_area("Nhập review cần kiểm tra", height=150)
    compare = st.checkbox("So sánh tất cả mô hình trên review này")
    if st.button("Phân tích", type="primary"):
        if not text.strip():
            st.warning("Hãy nhập nội dung review.")
        else:
            bundle = load_bundle(str(datasets[ds][model_name]))
            pred, p, ms, X = predict_one(bundle, text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Kết luận", "Nghi là GIẢ" if pred == 1 else "Có vẻ THẬT")
            c2.metric("Điểm 'giả' (0-1)", f"{p:.1%}")
            c3.metric("Độ trễ (TF-IDF + dự đoán)", f"{ms:.2f} ms")
            st.progress(min(max(p, 0.0), 1.0))
            if not is_probability(bundle):
                st.caption("Mô hình này không xuất xác suất; điểm hiển thị là sigmoid của điểm quyết định, chưa hiệu chuẩn.")

            fake_df, real_df = explain(bundle, X)
            if fake_df is not None:
                e1, e2 = st.columns(2)
                e1.subheader("Đẩy về GIẢ")
                e1.dataframe(fake_df, hide_index=True, use_container_width=True)
                e2.subheader("Đẩy về THẬT")
                e2.dataframe(real_df, hide_index=True, use_container_width=True)

            if compare:
                rows = []
                for mname, path in datasets[ds].items():
                    b = load_bundle(str(path))
                    pr, pp, ml, _ = predict_one(b, text)
                    rows.append({"Mô hình": mname, "Kết luận": "GIẢ" if pr else "THẬT",
                                 "Điểm giả": f"{pp:.1%}", "Độ trễ (ms)": round(ml, 2)})
                st.subheader("So sánh các mô hình")
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_results:
    shown = False
    for fname, title in [(f"{ds}_all_models.md", "Tổng hợp tất cả mô hình"),
                         (f"{ds}_table.md", "Phần 1: TF-IDF + mô hình tuyến tính"),
                         (f"{ds}_tab_table.md", "Phần 2: mô hình dạng bảng")]:
        table = OUT_DIR / fname
        if table.exists():
            st.subheader(title)
            st.markdown(table.read_text(encoding="utf-8"))
            shown = True
    if not shown:
        st.info("Chưa có bảng kết quả cho dataset này. Chạy benchmark.py / benchmark_tabular.py để tạo.")
    cols = st.columns(2)
    for col, suffix, title in [(cols[0], "eda", "Phân phối dữ liệu"), (cols[1], "scaling", "Thời gian train theo kích thước dữ liệu")]:
        img = OUT_DIR / f"{ds}_{suffix}.png"
        if img.exists():
            col.subheader(title)
            col.image(str(img))

with tab_about:
    st.markdown(
        """
**Bài toán:** phân loại review là thật hay giả/spam.

**Quy trình:** làm sạch dữ liệu, chia train/validation/test theo tỉ lệ nhãn, TF-IDF (fit trên train),
huấn luyện Logistic Regression / Linear SVM / Naive Bayes; ở phần 2 đưa văn bản về bảng số (TF-IDF + SVD + đặc trưng thủ công) cho XGBoost / TabM / TabPFN; đánh giá bằng F1 của lớp giả, ROC-AUC, PR-AUC.

**Hạn chế:** đây là mô hình baseline. Kết quả trên dataset này chưa chắc áp dụng được cho dữ liệu ở nơi khác.
"""
    )
