# Logistic Regression — Phân loại Email Spam

## 1. Giới thiệu

Logistic Regression là thuật toán Machine Learning dùng cho bài toán phân loại. Trong Lab01, thuật toán được sử dụng để phân loại email thành hai nhóm:

- **Ham (0):** Email bình thường.
- **Spam (1):** Email rác.

Mô hình học các trọng số (`weights`) và hệ số chệch (`bias`) từ dữ liệu TF-IDF để dự đoán xác suất email thuộc lớp Spam.

## 2. Nguyên lý hoạt động

### Bước 1 — Tính Linear Model

Mô hình tính tổng có trọng số của các đặc trưng đầu vào:

\[
z = Xw + b
\]

Trong đó:
- \(X\): Vector đặc trưng TF-IDF.
- \(w\): Vector trọng số.
- \(b\): Bias.

### Bước 2 — Hàm Sigmoid

Đưa kết quả về khoảng từ 0 đến 1:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

Giá trị thu được biểu diễn xác suất dự đoán email thuộc lớp Spam.

### Bước 3 — Tính sai số

\[
error = y_{predicted} - y
\]

Trong đó \(y\) là nhãn thực tế và \(y_{predicted}\) là xác suất dự đoán.

### Bước 4 — Cập nhật trọng số

\[
dw = \frac{X^T(error)}{n}
\]

\[
db = \frac{\sum error}{n}
\]

Cập nhật tham số:

\[
w = w - \alpha dw
\]

\[
b = b - \alpha db
\]

Quá trình lặp lại theo số vòng lặp `n_iterations`.

## 3. Các tham số

| Tham số | Ý nghĩa |
|---|---|
| `learning_rate` | Tốc độ cập nhật trọng số |
| `n_iterations` | Số vòng lặp huấn luyện |
| `weights` | Trọng số của các đặc trưng |
| `bias` | Hệ số chệch |
| `threshold` | Ngưỡng phân loại, mặc định 0.3 |

## 4. Quá trình dự đoán

Sau khi huấn luyện, mô hình tính xác suất bằng Sigmoid.

Trong Lab01, ngưỡng mặc định là 0.3:

- Nếu xác suất >= 0.3: dự đoán Spam (1).
- Nếu xác suất < 0.3: dự đoán Ham (0).

## 5. Triển khai trong Lab01

Thuật toán được cài đặt trực tiếp bằng NumPy trong:

`src/model.py`

Các phương thức chính:

- `__init__()`: Khởi tạo tham số.
- `_sigmoid()`: Tính hàm Sigmoid.
- `fit()`: Huấn luyện mô hình.
- `predict()`: Dự đoán nhãn email.

## 6. Ưu điểm và hạn chế

**Ưu điểm:**
- Dễ triển khai và giải thích.
- Phù hợp với bài toán phân loại nhị phân.
- Có thể xử lý dữ liệu văn bản được biểu diễn bằng TF-IDF.

**Hạn chế:**
- Khả năng mô hình hóa quan hệ phi tuyến còn hạn chế.
- Hiệu quả phụ thuộc vào cách biểu diễn đặc trưng và tham số huấn luyện.
