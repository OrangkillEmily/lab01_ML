# LAB01 — Phân loại Email Rác bằng Machine Learning

Dự án xây dựng hệ thống phân loại email thành **Ham (email bình thường, nhãn 0)** và **Spam (email rác, nhãn 1)** dựa trên nội dung văn bản.

Ba thuật toán được triển khai trực tiếp trong `src/model.py` gồm:

- Logistic Regression
- Naive Bayes (Gaussian Naive Bayes)
- Support Vector Machine (Linear SVM)

Quy trình thực hiện bao gồm khám phá dữ liệu (EDA), tiền xử lý văn bản, trích xuất đặc trưng TF-IDF, huấn luyện mô hình, đánh giá, tạo báo cáo và dự đoán email mới.

---

## 1. Tổng quan dự án (Project Overview)

### 1.1. Mục tiêu

Xây dựng hệ thống tự động phân loại email dựa trên nội dung văn bản nhằm nhận diện email Spam và email bình thường.

### 1.2. Bộ dữ liệu

Dự án sử dụng bộ dữ liệu SpamAssassin được lưu tại:

`data/raw/SpamAssassin.csv`

Dữ liệu chứa nội dung email và nhãn phân loại:

| Nhãn | Giá trị | Ý nghĩa |
|---|---:|---|
| Ham | 0 | Email bình thường |
| Spam | 1 | Email rác |

### 1.3. Các thuật toán sử dụng

| Thuật toán | Đặc điểm |
|---|---|
| Logistic Regression | Phân loại dựa trên hàm Sigmoid và Gradient Descent |
| Naive Bayes | Phân loại dựa trên định lý Bayes và phân phối Gaussian |
| SVM | Tìm siêu phẳng phân chia hai lớp với Margin tối ưu |

Các thuật toán được cài đặt bằng NumPy, không sử dụng trực tiếp các lớp mô hình tương ứng của Scikit-learn.

### 1.4. Công nghệ sử dụng

- Python
- NumPy
- pandas
- Scikit-learn (TF-IDF và chia dữ liệu)
- Matplotlib
- Seaborn
- PyYAML
- joblib / pickle
- Streamlit
- Jupyter Notebook

---

## 2. Cấu trúc dự án (Project Structure)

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
│   │
│   └── processed/
│       ├── train_clean.csv
│       ├── test_clean.csv
│       ├── X_train.pkl
│       ├── X_test.pkl
│       ├── y_train.pkl
│       └── y_test.pkl
│
├── docs/
│   ├── images/
│   │   ├── label_distribution.png
│   │   ├── confusion_matrix_all.png
│   │   ├── confusion_matrix_lr.png
│   │   ├── confusion_matrix_nb.png
│   │   ├── confusion_matrix_svm.png
│   │   └── roc_curve_all.png
│   │
│   ├── Lab01_descript.md
│   ├── Training_Phase.md
│   ├── Inference_Phase.md
│   ├── ReadmeForParameters.md
│   ├── LogisticRegression.md
│   ├── NaiveBayes.md
│   ├── SVM.md
│   ├── FILE_GUIDE.md
│   ├── EXECUTION_GUIDE.md
│   └── experiment_logs.csv
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── model_lr.pkl
│   ├── model_nb.pkl
│   └── model_svm.pkl
│
├── notebooks/
│   └── lab01.ipynb
│
├── reports/
│   ├── archive/
│   ├── figures/
│   ├── confusion_matrix_all.png
│   ├── confusion_matrix_lr.png
│   ├── confusion_matrix_nb.png
│   ├── confusion_matrix_svm.png
│   ├── metrics_summary.csv
│   └── inference_history.csv
│
├── logs/
│   └── pipeline_*.log
│
├── progress_results/
│   └── progress_*.json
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
│   ├── read_models.py
│   └── ___init___.py
│
├── app.py
├── config.yaml
├── requirements.txt
└── README.md
```

**Lưu ý:** Các file trong `docs/` như `LogisticRegression.md`, `NaiveBayes.md`, `SVM.md`, `FILE_GUIDE.md` và `EXECUTION_GUIDE.md` là những tài liệu bổ sung cần tạo theo hướng dẫn của dự án. Các file kết quả trong `data/processed/`, `models/`, `logs/` và `reports/` được tạo hoặc cập nhật trong quá trình thực thi.

---

## 3. Chức năng các thành phần (Project Components)

### 3.1. Thư mục data/

| Thành phần | Chức năng |
|---|---|
| `data/raw/` | Chứa dữ liệu email SpamAssassin ban đầu |
| `data/processed/` | Lưu dữ liệu sau tiền xử lý, tập Train/Test và đặc trưng TF-IDF |

### 3.2. Thư mục docs/

Chứa tài liệu mô tả hệ thống, thuật toán, quy trình thực hiện, tham số và kết quả thực nghiệm.

| File | Chức năng |
|---|---|
| `Lab01_descript.md` | Mô tả tổng quan bài thực hành và kết quả |
| `Training_Phase.md` | Trình bày quy trình huấn luyện |
| `Inference_Phase.md` | Trình bày quy trình dự đoán |
| `ReadmeForParameters.md` | Giải thích các tham số thực nghiệm |
| `LogisticRegression.md` | Nguyên lý thuật toán Logistic Regression |
| `NaiveBayes.md` | Nguyên lý thuật toán Naive Bayes |
| `SVM.md` | Nguyên lý thuật toán Support Vector Machine |
| `FILE_GUIDE.md` | Giải thích chức năng các file và thư mục |
| `EXECUTION_GUIDE.md` | Hướng dẫn cài đặt và thực thi dự án |
| `experiment_logs.csv` | Lưu thông tin lịch sử thực nghiệm |

### 3.3. Thư mục models/

Lưu các mô hình đã huấn luyện và bộ chuyển đổi đặc trưng TF-IDF.

| File | Chức năng |
|---|---|
| `tfidf_vectorizer.pkl` | Lưu TF-IDF Vectorizer |
| `model_lr.pkl` | Lưu Logistic Regression |
| `model_nb.pkl` | Lưu Naive Bayes |
| `model_svm.pkl` | Lưu SVM |

### 3.4. Thư mục reports/

Lưu kết quả đánh giá, biểu đồ, lịch sử dự đoán và các báo cáo thực nghiệm.

### 3.5. Thư mục logs/

Lưu nhật ký thực thi của từng lần chạy Pipeline.

Mỗi lần chạy tạo một file log riêng, giúp theo dõi trạng thái và thời gian thực hiện các giai đoạn.

### 3.6. Thư mục progress_results/

Lưu thông tin tiến trình thực hiện dưới định dạng JSON.

Mỗi lần chạy được định danh bằng một `Run_ID` riêng để quản lý trạng thái, dữ liệu đầu vào, đầu ra và kết quả của từng giai đoạn.

### 3.7. Thư mục src/

| File | Chức năng |
|---|---|
| `eda.py` | Khám phá, thống kê và trực quan hóa dữ liệu |
| `preprocess.py` | Làm sạch văn bản, chia Train/Test và tạo TF-IDF |
| `model.py` | Cài đặt ba thuật toán Logistic Regression, Naive Bayes và SVM |
| `train.py` | Huấn luyện và lưu các mô hình |
| `evaluate.py` | Đánh giá mô hình và tạo các biểu đồ kết quả |
| `predict.py` | Dự đoán email mới bằng các mô hình đã huấn luyện |
| `pipeline.py` | Điều phối toàn bộ quy trình Machine Learning |
| `report.py` | Tổng hợp kết quả và xuất báo cáo Markdown, HTML, PDF |
| `tracking.py` | Theo dõi tiến trình và ghi nhật ký thực thi |
| `visualize.py` | Hỗ trợ tạo và lưu các biểu đồ |
| `read_models.py` | Hỗ trợ đọc thông tin mô hình đã lưu |

---

## 4. Quy trình hoạt động (Workflow)

Dự án được tổ chức theo các giai đoạn:

```text
             SpamAssassin.csv
                    |
                    v
          Exploratory Data Analysis
                    |
                    v
              Preprocessing
                    |
          +---------+---------+
          |                   |
          v                   v
      Clean Text          Remove Duplicates
          |                   |
          +---------+---------+
                    |
                    v
              Train/Test Split
                    |
                    v
                 TF-IDF
                    |
          +---------+---------+
          |                   |
          v                   v
      Training              Testing
          |
          +-------------------+
          |         |         |
          v         v         v
         LR        NB        SVM
          |         |         |
          +---------+---------+
                    |
                    v
                Evaluation
                    |
                    v
              Metrics & Charts
                    |
                    v
                 Reporting
                    |
                    v
                 Inference
                    |
                    v
              Ham / Spam
```

### Các giai đoạn chính

1. **EDA:** Khám phá dữ liệu, thống kê giá trị thiếu, trùng lặp và phân bố nhãn.
2. **Preprocessing:** Làm sạch nội dung email, loại bỏ dữ liệu không hợp lệ và chia tập Train/Test.
3. **TF-IDF:** Chuyển đổi nội dung email thành vector đặc trưng.
4. **Training:** Huấn luyện ba mô hình Machine Learning.
5. **Evaluation:** Đánh giá mô hình trên tập Train và Test.
6. **Reporting:** Tổng hợp kết quả thực nghiệm thành báo cáo.
7. **Inference:** Sử dụng các mô hình đã huấn luyện để phân loại email mới.

---

## 5. Yêu cầu môi trường (Requirements)

- Python 3.10 trở lên.
- Các thư viện được liệt kê trong `requirements.txt`.
- Dữ liệu `data/raw/SpamAssassin.csv` có sẵn trong repository.

## 6. Cài đặt môi trường (Installation)

Mở terminal tại thư mục gốc của dự án.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường, có thể sử dụng Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux / Git Bash

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 7. Cấu hình thực nghiệm (Configuration)

Các tham số thực nghiệm được khai báo trong file `config.yaml`.

### 7.1. Tham số dữ liệu

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `test_size` | 0.2 | Tỷ lệ dữ liệu dành cho tập Test |
| `random_state` | 42 | Giá trị cố định để chia dữ liệu có thể tái lập |

### 7.2. Tham số TF-IDF

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `max_features` | 10000 | Số lượng đặc trưng tối đa |
| `ngram_range` | [1, 2] | Sử dụng Unigram và Bigram |

### 7.3. Tham số Logistic Regression

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `learning_rate` | 0.1 | Tốc độ cập nhật trọng số |
| `n_iterations` | 1000 | Số vòng lặp huấn luyện |

### 7.4. Tham số Naive Bayes

Naive Bayes sử dụng các tham số được tính toán trực tiếp từ dữ liệu huấn luyện:

- `classes`: Các lớp phân loại.
- `mean`: Giá trị trung bình.
- `var`: Phương sai.
- `priors`: Xác suất tiên nghiệm.

Không khai báo tham số huấn luyện riêng trong `config.yaml`.

### 7.5. Tham số SVM

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `learning_rate` | 0.01 | Tốc độ cập nhật trọng số |
| `lambda_param` | 0.01 | Hệ số Regularization |
| `n_iterations` | 100 | Số vòng lặp huấn luyện |

### 7.6. Tham số Tuning

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `enabled` | false | Bật/tắt quá trình Tuning |
| `cv` | 5 | Số Fold Cross Validation |
| `scoring` | f1 | Chỉ số dùng để đánh giá Tuning |

**Lưu ý:** Các tham số trong bảng được đọc từ `config.yaml` theo cách triển khai tương ứng. Ngưỡng dự đoán Logistic Regression hiện được khai báo mặc định là `0.3` trong phương thức `predict()` của `src/model.py`, không phải tham số trong `config.yaml`.

---

## 8. Chạy dự án (Execution)

### 8.1. Khám phá dữ liệu (EDA)

```bash
python src/eda.py
```

Chương trình thực hiện:

- Thống kê kích thước dữ liệu.
- Kiểm tra giá trị thiếu.
- Kiểm tra dữ liệu trùng lặp.
- Thống kê phân bố nhãn Ham/Spam.
- Phân tích độ dài email.
- Tạo biểu đồ trực quan hóa.

Các biểu đồ được lưu trong `docs/images/` và thư mục hình ảnh theo từng Run_ID trong `reports/figures/`.

### 8.2. Chạy toàn bộ Pipeline

```bash
python src/pipeline.py
```

Pipeline thực hiện tuần tự:

1. EDA.
2. Preprocessing.
3. Training.
4. Evaluation.

Trong quá trình chạy, hệ thống tự động tạo `Run_ID` để theo dõi tiến trình, ghi log và lưu kết quả.

### 8.3. Bỏ qua EDA

```bash
python src/pipeline.py --skip-eda
```

### 8.4. Bỏ qua Preprocessing

```bash
python src/pipeline.py --skip-preprocess
```

Điều kiện: Các tập dữ liệu đã xử lý phải tồn tại và tương thích.

### 8.5. Bỏ qua Training

```bash
python src/pipeline.py --skip-preprocess --skip-train
```

Điều kiện: Dữ liệu đã xử lý và các mô hình đã huấn luyện phải tồn tại, tương thích.

### 8.6. Đánh giá mô hình riêng

```bash
python src/evaluate.py
```

Chương trình đánh giá ba mô hình trên tập Train và Test, tính toán các chỉ số và lưu kết quả vào `reports/`.

### 8.7. Tạo báo cáo

Sau khi Pipeline chạy thành công, thực hiện:

```bash
python src/report.py
```

Hệ thống tự động lấy Run_ID gần nhất và tổng hợp:

- Thông tin tiến trình.
- Metrics của các mô hình.
- Biểu đồ thực nghiệm.
- Nội dung log.

Báo cáo được xuất thành ba định dạng:

```text
reports/
├── report_<Run_ID>.md
├── report_<Run_ID>.html
└── report_<Run_ID>.pdf
```

Có thể chỉ định Run_ID cần tạo báo cáo:

```bash
python src/report.py --run-id <Run_ID>
```

### 8.8. Dự đoán email mới (Inference)

Sau khi đã có các mô hình và TF-IDF Vectorizer:

```bash
python src/predict.py
```

Nhập nội dung email khi được yêu cầu.

Nhập `exit` để thoát chương trình.

Có thể truyền trực tiếp nội dung email:

```bash
python src/predict.py --text "Congratulations! You have won a prize"
```

Có thể xuất kết quả dưới dạng JSON:

```bash
python src/predict.py --text "Congratulations! You have won a prize" --json
```

Hệ thống thực hiện:

1. Làm sạch nội dung email.
2. Chuyển đổi email thành vector TF-IDF.
3. Đưa dữ liệu qua ba mô hình.
4. Hiển thị kết quả Ham/Spam.
5. Lưu lịch sử dự đoán và thông tin Run_ID.

### 8.9. Chạy Notebook

Mở file:

`notebooks/lab01.ipynb`

Sử dụng Jupyter Notebook hoặc VS Code để thực hiện các cell theo thứ tự.

Notebook dùng để trình bày và thực nghiệm các giai đoạn của bài Lab.

---

## 9. Kết quả thực nghiệm (Experimental Results)

Bảng dưới đây trình bày kết quả đánh giá ba mô hình trên tập Train và Test theo số liệu thực nghiệm.

| Mô hình | Tập dữ liệu | Accuracy | Precision | Recall | F1-score | TPR | FPR | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Train | 95.35% | 90.08% | 95.30% | 92.62% | 95.30% | 4.62% | 3136 | 152 | 68 | 1380 |
| Logistic Regression | Test | 93.16% | 84.69% | 94.75% | 89.44% | 94.75% | 7.54% | 760 | 62 | 19 | 343 |
| Naive Bayes | Train | 99.62% | 98.97% | 99.79% | 99.38% | 99.79% | 0.46% | 3273 | 15 | 3 | 1445 |
| Naive Bayes | Test | 97.30% | 96.35% | 94.75% | 95.54% | 94.75% | 1.58% | 809 | 13 | 19 | 343 |
| SVM | Train | 71.94% | 88.89% | 9.39% | 16.99% | 9.39% | 0.52% | 3271 | 17 | 1312 | 136 |
| SVM | Test | 71.88% | 89.19% | 9.12% | 16.54% | 9.12% | 0.49% | 818 | 4 | 329 | 33 |

### 9.1. Ý nghĩa các chỉ số

- **Accuracy:** Tỷ lệ dự đoán đúng trên tổng số mẫu.
- **Precision:** Tỷ lệ email được dự đoán là Spam thực sự thuộc lớp Spam.
- **Recall:** Tỷ lệ email Spam thực tế được mô hình phát hiện đúng.
- **F1-score:** Trung bình điều hòa giữa Precision và Recall.
- **TPR (True Positive Rate):** Tỷ lệ phát hiện đúng lớp Spam; trong bảng này bằng Recall.
- **FPR (False Positive Rate):** Tỷ lệ email Ham bị phân loại nhầm thành Spam.
- **TN (True Negative):** Số email Ham được phân loại đúng.
- **FP (False Positive):** Số email Ham bị phân loại nhầm thành Spam.
- **FN (False Negative):** Số email Spam bị phân loại nhầm thành Ham.
- **TP (True Positive):** Số email Spam được phân loại đúng.

### 9.2. Nhận xét và so sánh các mô hình

#### Logistic Regression

Trên tập Train, Logistic Regression đạt Accuracy 95.35% và F1-score 92.62%. Trên tập Test, Accuracy đạt 93.16%, Precision đạt 84.69%, Recall đạt 94.75% và F1-score đạt 89.44%.

Mô hình có khả năng phát hiện Spam khá tốt, chỉ bỏ sót 19 email Spam trên tập Test. Tuy nhiên, mô hình có 62 FP, tức là một số lượng đáng kể email bình thường bị phân loại nhầm thành Spam. FPR đạt 7.54%, cao hơn Naive Bayes.

**Đánh giá:** Logistic Regression phù hợp khi ưu tiên phát hiện nhiều email Spam, nhưng cần cải thiện Precision để giảm tình trạng email bình thường bị đưa vào thư mục Spam.

#### Naive Bayes

Naive Bayes đạt kết quả tốt nhất trong ba mô hình trên tập Test, với Accuracy 97.30%, Precision 96.35%, Recall 94.75% và F1-score 95.54%.

Mô hình có 809 TN, 13 FP, 19 FN và 343 TP trên tập Test. FPR chỉ đạt 1.58%, thấp hơn đáng kể so với Logistic Regression.

Trên tập Train, Naive Bayes đạt F1-score 99.38%, cao hơn mức 95.54% trên tập Test.

**Đánh giá:** Naive Bayes là mô hình tốt nhất trong lần thực nghiệm này xét theo Accuracy, Precision và F1-score trên tập Test. Đây là lựa chọn phù hợp nếu cần cân bằng giữa phát hiện Spam và hạn chế cảnh báo nhầm.

#### Support Vector Machine (SVM)

SVM đạt Accuracy 71.94% trên tập Train và 71.88% trên tập Test. Tuy nhiên, Recall chỉ đạt 9.39% trên Train và 9.12% trên Test; F1-score lần lượt là 16.99% và 16.54%.

Trên tập Test, mô hình chỉ phát hiện đúng 33 email Spam và bỏ sót 329 email Spam. Mặc dù Precision đạt 89.19% và FPR chỉ đạt 0.49%, Recall thấp cho thấy mô hình dự đoán rất ít email Spam thành công.

**Đánh giá:** SVM chưa phù hợp với mục tiêu phân loại Spam trong cấu hình thực nghiệm hiện tại. Cần kiểm tra cách triển khai, cách biểu diễn đặc trưng và tham số mô hình trước khi sử dụng.

### 9.3. So sánh tổng thể

| Tiêu chí trên tập Test | Logistic Regression | Naive Bayes | SVM |
|---|---:|---:|---:|
| Accuracy | 93.16% | **97.30%** | 71.88% |
| Precision | 84.69% | **96.35%** | 89.19% |
| Recall | **94.75%** | **94.75%** | 9.12% |
| F1-score | 89.44% | **95.54%** | 16.54% |
| FPR | 7.54% | 1.58% | **0.49%** |
| FP | 62 | **13** | 4 |
| FN | **19** | **19** | 329 |

Naive Bayes có Accuracy, Precision và F1-score cao nhất trên tập Test. Logistic Regression và Naive Bayes có Recall bằng nhau ở mức 94.75%, nhưng Naive Bayes có ít FP hơn đáng kể.

SVM có FPR thấp nhất nhưng bỏ sót quá nhiều email Spam, vì vậy không thể chỉ dựa vào FPR để kết luận mô hình hoạt động tốt.

### 9.4. Kết luận thực nghiệm

Dựa trên kết quả thực nghiệm, **Naive Bayes là mô hình được đề xuất cho hệ thống phân loại email Spam**.

Mô hình đạt Accuracy 97.30% và F1-score 95.54% trên tập Test, đồng thời có Precision 96.35% và FPR 1.58%.

So với Logistic Regression, Naive Bayes giữ được Recall tương đương nhưng giảm số email bình thường bị phân loại nhầm thành Spam từ 62 xuống 13.

Logistic Regression vẫn là một lựa chọn đáng cân nhắc khi ưu tiên khả năng phát hiện Spam. Trong khi đó, SVM cần được kiểm tra và điều chỉnh thêm vì Recall hiện tại quá thấp.

Kết quả này chỉ phản ánh bộ dữ liệu và cấu hình của lần thực nghiệm được cung cấp. Khi thay đổi dữ liệu, bước tiền xử lý hoặc tham số mô hình, hiệu suất có thể thay đổi. Nếu chạy lại Pipeline, cần cập nhật bảng metrics và phần nhận xét theo kết quả mới.

---

## 10. Tài liệu hướng dẫn (Documentation)

Các tài liệu chi tiết được lưu trong thư mục `docs/`.

| Tài liệu | Nội dung |
|---|---|
| `Lab01_descript.md` | Mô tả tổng quan bài thực hành và kết quả |
| `Training_Phase.md` | Giải thích quy trình huấn luyện mô hình |
| `Inference_Phase.md` | Giải thích quy trình dự đoán email |
| `ReadmeForParameters.md` | Giải thích các tham số thực nghiệm |
| `LogisticRegression.md` | Nguyên lý và cách hoạt động của Logistic Regression |
| `NaiveBayes.md` | Nguyên lý và cách hoạt động của Naive Bayes |
| `SVM.md` | Nguyên lý và cách hoạt động của SVM |
| `FILE_GUIDE.md` | Hướng dẫn chức năng các file trong dự án |
| `EXECUTION_GUIDE.md` | Hướng dẫn cài đặt và thực thi Lab01 |

---

## 11. Lưu ý khi sử dụng (Notes)

- Cần chạy Pipeline để tạo dữ liệu đã xử lý và các mô hình trước khi thực hiện dự đoán.
- Khi sử dụng tùy chọn bỏ qua một giai đoạn, cần bảo đảm các dữ liệu đầu ra tương ứng đã tồn tại và tương thích.
- Mỗi lần chạy Pipeline được quản lý bằng một Run_ID riêng.
- Các file log và progress được lưu riêng để thuận tiện theo dõi lịch sử thực nghiệm.
- Báo cáo Markdown, HTML và PDF được tạo riêng theo Run_ID.
- Khi thay đổi tham số hoặc dữ liệu, nên chạy lại Pipeline và cập nhật kết quả thực nghiệm.
- Không sử dụng dữ liệu email cá nhân hoặc nhạy cảm khi kiểm thử nếu chưa được phép.

---

## 12. Công nghệ sử dụng (Technologies)

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| NumPy | Cài đặt thuật toán Machine Learning |
| pandas | Đọc và xử lý dữ liệu |
| Scikit-learn | TF-IDF và chia dữ liệu |
| Matplotlib | Trực quan hóa kết quả |
| Seaborn | Hỗ trợ biểu đồ thống kê |
| PyYAML | Đọc cấu hình YAML |
| joblib / pickle | Lưu và tải mô hình |
| Streamlit | Hỗ trợ giao diện ứng dụng |
| Jupyter Notebook | Thực nghiệm và trình bày kết quả |

