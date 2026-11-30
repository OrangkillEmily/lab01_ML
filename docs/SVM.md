# Support Vector Machine (SVM) — Phân loại Email Spam

## 1. Giới thiệu

Support Vector Machine (SVM) là thuật toán Machine Learning dùng để phân loại dữ liệu bằng cách tìm một siêu phẳng (Hyperplane) phân chia các lớp.

Trong Lab01, SVM được sử dụng để phân loại email:

- Ham (0): Email bình thường.
- Spam (1): Email rác.

Mô hình được cài đặt trực tiếp bằng NumPy và sử dụng phương pháp cập nhật trọng số dựa trên Hinge Loss.

## 2. Nguyên lý hoạt động

### Bước 1 — Biểu diễn nhãn

SVM chuyển nhãn từ:

- Ham: 0
- Spam: 1

Thành:

- Ham: -1
- Spam: +1

### Bước 2 — Tính điểm dự đoán

\[
f(x)=w^Tx+b
\]

Trong đó:
- \(w\): Vector trọng số.
- \(x\): Vector đặc trưng TF-IDF.
- \(b\): Bias.

### Bước 3 — Kiểm tra Margin

Điều kiện:

\[
y_i f(x_i)\geq 1
\]

- Nếu điều kiện đúng: Mẫu nằm ngoài hoặc trên Margin, chỉ cập nhật Regularization.
- Nếu điều kiện sai: Mẫu vi phạm Margin, cập nhật cả Regularization và thành phần Hinge Loss.

### Bước 4 — Cập nhật trọng số

Khi mẫu thỏa mãn Margin:

\[
w \leftarrow w-\alpha(2\lambda w)
\]

Khi mẫu vi phạm Margin:

\[
w \leftarrow w-\alpha(2\lambda w-y_ix_i)
\]

Đồng thời cập nhật Bias:

\[
b \leftarrow b+\alpha y_i
\]

Trong đó:
- \(\alpha\): Learning Rate.
- \(\lambda\): Lambda Parameter.
- \(y_i\): Nhãn đã chuyển thành -1 hoặc +1.

### Bước 5 — Dự đoán

Mô hình tính:

\[
f(x)=w^Tx+b
\]

Quy tắc phân loại:

- Nếu \(f(x)\geq 0\): Spam (1).
- Nếu \(f(x)<0\): Ham (0).

## 3. Các tham số

| Tham số | Ý nghĩa |
|---|---|
| `learning_rate` | Tốc độ cập nhật trọng số |
| `lambda_param` | Hệ số Regularization |
| `n_iterations` | Số vòng lặp huấn luyện |
| `weights` | Vector trọng số |
| `bias` | Hệ số chệch |

## 4. Triển khai trong Lab01

Thuật toán được cài đặt trong `src/model.py`.

Các phương thức chính:

- `__init__()`: Khởi tạo tham số.
- `fit()`: Huấn luyện và cập nhật trọng số.
- `predict()`: Dự đoán nhãn dựa trên dấu của điểm phân loại.

Mô hình hỗ trợ xử lý dữ liệu Sparse Matrix từ TF-IDF để tiết kiệm bộ nhớ.

## 5. Ưu điểm và hạn chế

**Ưu điểm:**
- Hoạt động tốt với dữ liệu có nhiều đặc trưng.
- Phù hợp với dữ liệu văn bản dạng vector.
- Có khả năng phân loại với ranh giới rõ ràng giữa các lớp.

**Hạn chế:**
- Cần lựa chọn Learning Rate và Regularization phù hợp.
- Quá trình huấn luyện có thể tốn thời gian khi dữ liệu lớn.
- Hiệu suất phụ thuộc vào cách biểu diễn đặc trưng và quá trình tối ưu.

**Lưu ý:** SVM trong Lab01 là phiên bản Linear SVM tự cài đặt, không sử dụng Kernel SVM.
