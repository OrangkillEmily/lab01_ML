# FILE GUIDE — LAB01

## 1. Giới thiệu

Tài liệu này mô tả chức năng của các thư mục và file trong dự án Lab01 — Phân loại Email Spam bằng Machine Learning.

## 2. Cấu trúc dự án

```text
lab01_ML/
│
├── agents/
│   ├── LAB.md
│   ├── RULES.md
│   └── stepByStep.md
│
├── data/
│   ├── raw/
│   │   └── SpamAssassin.csv
│   └── processed/
│
├── docs/
│   ├── Lab01_descript.md
│   ├── Training_Phase.md
│   ├── Inference_Phase.md
│   ├── ReadmeForParameters.md
│   ├── LogisticRegression.md
│   ├── NaiveBayes.md
│   ├── SVM.md
│   ├── FILE_GUIDE.md
│   └── EXECUTION_GUIDE.md
│
├── models/
│
├── notebooks/
│   └── lab01.ipynb
│
├── reports/
│
├── src/
│   ├── eda.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── pipeline.py
│   ├── report.py
│   ├── tracking.py
│   ├── visualize.py
│   └── read_models.py
│
├── config.yaml
├── requirements.txt
└── README.md
```

## 3. Chức năng các thư mục

| Thư mục | Chức năng |
|---|---|
| `agents/` | Lưu hướng dẫn, quy tắc và kế hoạch thực hiện |
| `data/raw/` | Chứa dữ liệu email SpamAssassin ban đầu |
| `data/processed/` | Lưu dữ liệu sau tiền xử lý |
| `docs/` | Chứa tài liệu mô tả, lý thuyết và hướng dẫn |
| `models/` | Lưu mô hình và TF-IDF Vectorizer đã huấn luyện |
| `notebooks/` | Chứa Notebook thực nghiệm |
| `reports/` | Lưu báo cáo, metrics và lịch sử dự đoán |
| `src/` | Chứa mã nguồn triển khai hệ thống |

## 4. Chức năng các file trong src/

| File | Chức năng |
|---|---|
| `eda.py` | Khám phá và thống kê dữ liệu |
| `preprocess.py` | Làm sạch văn bản, chia Train/Test và tạo TF-IDF |
| `model.py` | Cài đặt Logistic Regression, Naive Bayes và SVM |
| `train.py` | Huấn luyện và lưu các mô hình |
| `evaluate.py` | Đánh giá mô hình bằng các chỉ số phân loại |
| `predict.py` | Dự đoán email mới |
| `pipeline.py` | Điều phối các giai đoạn thực nghiệm |
| `report.py` | Tổng hợp và xuất báo cáo |
| `tracking.py` | Theo dõi trạng thái và lịch sử chạy |
| `visualize.py` | Tạo và lưu biểu đồ |
| `read_models.py` | Hỗ trợ đọc thông tin các mô hình |

## 5. Các file cấu hình và thực thi

| File | Chức năng |
|---|---|
| `config.yaml` | Khai báo các tham số thực nghiệm |
| `requirements.txt` | Danh sách thư viện cần cài đặt |
| `README.md` | Giới thiệu và hướng dẫn sử dụng dự án |
| `notebooks/lab01.ipynb` | Thực nghiệm và trình bày kết quả bằng Notebook |

## 6. Luồng hoạt động tổng thể

```text
SpamAssassin.csv
       |
       v
     EDA
       |
       v
 Preprocessing
       |
       v
   TF-IDF
       |
       v
  Train/Test
       |
       v
    Training
       |
       +----------------+
       |        |       |
       v        v       v
      LR       NB      SVM
       |        |       |
       +--------+-------+
                |
                v
            Evaluation
                |
                v
             Reporting
                |
                v
             Inference
```

## 7. Kết luận

Dự án được tổ chức theo từng thành phần riêng biệt nhằm giúp việc quản lý, kiểm tra và bảo trì mã nguồn thuận tiện hơn. Mỗi file đảm nhận một nhiệm vụ cụ thể trong quy trình phân loại email Spam.
