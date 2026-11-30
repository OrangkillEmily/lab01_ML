# Naive Bayes — Phân loại Email Spam

## 1. Giới thiệu

Naive Bayes là thuật toán phân loại dựa trên định lý Bayes. Thuật toán sử dụng xác suất để xác định một email thuộc lớp Ham hay Spam.

Trong Lab01, mô hình được triển khai theo phương pháp Gaussian Naive Bayes.

## 2. Nguyên lý hoạt động

### Bước 1 — Định lý Bayes

\[
P(C|X)=\frac{P(X|C)P(C)}{P(X)}
\]

Trong đó:

- \(P(C|X)\): Xác suất email thuộc lớp C khi biết đặc trưng X.
- \(P(X|C)\): Xác suất xuất hiện đặc trưng X trong lớp C.
- \(P(C)\): Xác suất tiên nghiệm của lớp C.
- \(P(X)\): Xác suất của đặc trưng đầu vào.

### Bước 2 — Tính xác suất tiên nghiệm

\[
P(C)=\frac{N_C}{N}
\]

Trong đó:
- \(N_C\): Số email thuộc lớp C.
- \(N\): Tổng số email huấn luyện.

### Bước 3 — Tính trung bình và phương sai

Với mỗi lớp, mô hình tính trung bình:

\[
\mu = E[X]
\]

Và phương sai:

\[
\sigma^2=E[X^2]-E[X]^2
\]

Phương sai được giới hạn tối thiểu bằng \(10^{-9}\) để tránh chia cho 0.

### Bước 4 — Tính Gaussian Likelihood

Mô hình giả định các đặc trưng tuân theo phân phối Gaussian:

\[
P(x|C)=
\frac{1}{\sqrt{2\pi\sigma^2}}
e^{-\frac{(x-\mu)^2}{2\sigma^2}}
\]

Trong triển khai, mô hình sử dụng log-likelihood:

\[
\log P(X|C)=
-\frac{1}{2}
\sum_j
\left[
\log(2\pi\sigma_j^2)
+\frac{(x_j-\mu_j)^2}{\sigma_j^2}
\right]
\]

### Bước 5 — Chọn lớp dự đoán

Mô hình tính:

\[
Score(C)=\log P(C)+\log P(X|C)
\]

Sau đó chọn lớp có điểm số cao nhất:

\[
\hat{C}=\arg\max_C Score(C)
\]

## 3. Các tham số

| Thuộc tính | Ý nghĩa |
|---|---|
| `classes` | Danh sách các lớp phân loại |
| `mean` | Giá trị trung bình của đặc trưng theo từng lớp |
| `var` | Phương sai của đặc trưng theo từng lớp |
| `priors` | Xác suất tiên nghiệm của từng lớp |

## 4. Triển khai trong Lab01

Thuật toán được cài đặt trong `src/model.py`.

Các phương thức chính:

- `fit()`: Tính toán classes, mean, var và priors.
- `_log_likelihood()`: Tính log xác suất Gaussian.
- `_predict_single()`: Tính điểm hậu nghiệm và chọn lớp.
- `predict()`: Dự đoán lần lượt từng email.

## 5. Ưu điểm và hạn chế

**Ưu điểm:**
- Dễ triển khai.
- Tốc độ huấn luyện và dự đoán nhanh.
- Phù hợp với dữ liệu văn bản có số lượng đặc trưng lớn.

**Hạn chế:**
- Giả định các đặc trưng độc lập có điều kiện theo lớp.
- Gaussian Naive Bayes giả định đặc trưng có phân phối Gaussian.
- Kết quả phụ thuộc vào giả định phân phối dữ liệu.

**Lưu ý:** Lab01 sử dụng Gaussian Naive Bayes, không phải Multinomial Naive Bayes.
