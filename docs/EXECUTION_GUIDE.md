# EXECUTION GUIDE — LAB01

## 1. Giới thiệu

Tài liệu hướng dẫn thực thi dự án Lab01 — Phân loại Email Spam bằng Machine Learning.

Hệ thống sử dụng ba thuật toán:

- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)

## 2. Yêu cầu môi trường

- Python 3.10 trở lên.
- Các thư viện được khai báo trong `requirements.txt`.
- Dataset `data/raw/SpamAssassin.csv`.

## 3. Cài đặt môi trường

Mở terminal tại thư mục gốc `lab01_ML`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Thực thi dự án

### Step 1 — Khám phá dữ liệu (EDA)

```bash
python src/eda.py
```

Thực hiện thống kê dữ liệu, kiểm tra giá trị thiếu, dữ liệu trùng lặp và phân bố nhãn.

### Step 2 — Tiền xử lý dữ liệu

```bash
python src/preprocess.py
```

Các công việc chính:

- Loại bỏ dữ liệu thiếu.
- Loại bỏ email trùng lặp.
- Làm sạch nội dung email.
- Chia dữ liệu Train/Test.
- Chuyển đổi văn bản thành TF-IDF.
- Lưu dữ liệu đã xử lý.

### Step 3 — Huấn luyện mô hình

```bash
python src/train.py
```

Huấn luyện ba mô hình Logistic Regression, Naive Bayes và SVM từ dữ liệu Train.

Các mô hình được lưu trong thư mục `models/`.

### Step 4 — Đánh giá mô hình

```bash
python src/evaluate.py
```

Đánh giá kết quả trên dữ liệu Train và Test thông qua các chỉ số phân loại và Confusion Matrix.

### Step 5 — Chạy toàn bộ Pipeline

Thay vì chạy từng bước riêng lẻ, có thể thực thi toàn bộ quy trình bằng:

```bash
python src/pipeline.py
```

Pipeline tự động thực hiện:

1. EDA.
2. Preprocessing.
3. Training.
4. Evaluation.

Có thể bỏ qua EDA:

```bash
python src/pipeline.py --skip-eda
```

Có thể bỏ qua EDA và Preprocessing:

```bash
python src/pipeline.py --skip-eda --skip-preprocess
```

Có thể bỏ qua EDA, Preprocessing và Training để chạy lại Evaluation:

```bash
python src/pipeline.py --skip-eda --skip-preprocess --skip-train
```

**Lưu ý:** Khi bỏ qua một giai đoạn, các dữ liệu hoặc mô hình đầu ra tương ứng phải tồn tại và tương thích.

## 5. Dự đoán Email mới

Sau khi hoàn thành Training Phase, chạy:

```bash
python src/predict.py
```

Nhập nội dung email cần phân loại.

Nhập `exit` để kết thúc chương trình.

Có thể dự đoán trực tiếp bằng tham số:

```bash
python src/predict.py --text "Congratulations! You have won a prize"
```

## 6. Chạy Notebook

Mở:

`notebooks/lab01.ipynb`

Sử dụng Jupyter Notebook hoặc VS Code để thực hiện các cell theo thứ tự.

## 7. Kết quả đầu ra

| Thư mục | Nội dung |
|---|---|
| `data/processed/` | Dữ liệu đã tiền xử lý |
| `models/` | Các mô hình và TF-IDF Vectorizer |
| `reports/` | Metrics, biểu đồ và lịch sử dự đoán |
| `logs/` | Nhật ký thực thi |
| `progress_results/` | Kết quả theo dõi tiến trình |
| `reports/figures/` | Các biểu đồ thực nghiệm |

## 8. Kết luận

Sau khi thực thi thành công, hệ thống có thể sử dụng ba mô hình đã huấn luyện để phân loại email mới thành Ham hoặc Spam.
