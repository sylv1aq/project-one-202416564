# PRJ1 – Phát hiện review giả

Hai notebook Colab chạy từ đầu đến cuối (mỗi notebook tự ghi các file .py cần thiết):
- `PRJ1_fake_review_colab.ipynb`  : phần 1, TF-IDF + LogReg / LinearSVM / NaiveBayes (bản gốc của bạn)
- `PRJ1_phan2_v2.ipynb`           : phần 2 (bản v2, đã vá, ô đánh số A1..F4), XGBoost / TabM / TabPFN + gộp kết quả + demo Gradio

| File | Việc |
|---|---|
| `common.py` | đọc CSV, tự đoán cột văn bản/nhãn, làm sạch |
| `inspect_data.py` | thống kê và biểu đồ dữ liệu |
| `benchmark.py` | phần 1: TF-IDF + mô hình tuyến tính, đo chỉ số và chi phí |
| `features.py` | cầu nối văn bản -> bảng số (TF-IDF+SVD, đặc trưng thủ công, cột phụ) |
| `tabular_models.py` | XGBoost, TabM, TabPFN, LogReg trên đặc trưng bảng |
| `benchmark_tabular.py` | phần 2: chạy và đo các mô hình trên |
| `make_summary.py` | gộp phần 1 + phần 2 thành một bảng/biểu đồ |
| `inference.py`, `demo_gradio.py`, `app.py` | demo (Gradio và Streamlit) |
| `report/` | báo cáo LaTeX (XeLaTeX), xem đầu file `main.tex` |

Chạy cục bộ: `pip install -r requirements.txt`, rồi xem phụ lục A của báo cáo để biết các lệnh.
