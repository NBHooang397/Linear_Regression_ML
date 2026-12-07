# Dự Đoán Giá Nhà — Linear Regression & Gradient Descent (From Scratch)

Dự án Machine Learning đầu tay tự xây dựng thuật toán **Linear Regression (Hồi quy tuyến tính)** kết hợp **Batch Gradient Descent** và hàm mất mát **MSE (Mean Squared Error)** bằng **Python + NumPy** từ con số 0, sau đó đối chiếu trực tiếp với thư viện chuẩn **`scikit-learn`**.

---

## Mục Tiêu Dự Án

- Hiểu sâu bản chất toán học của quá trình huấn luyện qua từng **Epoch** (Forward Pass, Loss, Gradient, Parameter Update, Early Stopping).
- Thực hành quy trình ML khoa học tránh **Data Leakage (rò rỉ dữ liệu)**:
  - Khám phá dữ liệu (**EDA**) trước khi mô hình hóa.
  - Chia dữ liệu thành **Train (70%) / Validation (15%) / Test (15%)** sau khi xáo trộn ngẫu nhiên (`seed=42`).
  - Chuẩn hóa **Z-score** (`fit` chỉ trên tập Train, `transform` cho Train / Validation / Test).
  - Thiết lập mốc **Baseline**, thử nghiệm nhiều mức `learning_rate` trên tập Validation, và chỉ đánh giá trên tập Test **1 lần duy nhất**.
- Trực quan hóa 5 biểu đồ kiểm chứng từ đầu vào đến đánh giá cuối cùng.
- Đối chiếu trọng số `(w, b)` và các chỉ số (`RMSE`, `MAE`, `R²`) giữa mô hình tự code tay và `sklearn.linear_model.LinearRegression`.

---

## Cấu Trúc Thư Mục

```text
Linear_Regression_ML/
├── data/
│   └── house_prices.csv            # Bộ dữ liệu mẫu 300 căn nhà (4 cột)
├── outputs/
│   ├── 01_eda_scratter.png         # Biểu đồ phân tán từng đặc trưng vs giá nhà
│   ├── 02_scaling_comparison.png   # Phân phối dữ liệu trước và sau Z-score
│   ├── 03_learning_curve.png       # So sánh learning_rate & Train vs Val Loss
│   ├── 04_weight_trajectory.png    # Quá trình hội tụ của trọng số w và bias b
│   └── 05_test_evaluation.png      # Đánh giá trên tập Test (Actual vs Predicted & Residual)
├── src/
│   ├── generate_data.py            # Sinh bộ dữ liệu mẫu có nhiễu chuẩn
│   ├── eda.py                      # Thống kê mô tả & vẽ biểu đồ EDA
│   ├── data_utils.py               # Đọc CSV, chia Train/Val/Test, chuẩn hóa Z-score
│   ├── metrics.py                  # Tự cài đặt MSE, RMSE, MAE, R²
│   ├── model.py                    # Lớp LinearRegression tự code tay (Gradient Descent + Early Stopping)
│   ├── visualize.py                # Các hàm vẽ biểu đồ kiểm chứng
│   ├── check_step2.py              # Kiểm tra tiền xử lý & tính mốc Baseline
│   ├── check_step3.py              # Kiểm tra huấn luyện mô hình & dự đoán mẫu
│   └── compare_sklearn.py          # Đối chiếu mô hình tự code tay với scikit-learn
├── EXAMPLE.py                      # Code mẫu tham khảo ban đầu
├── main.py                         # Pipeline chạy chính từ đầu đến cuối
└── README.md
```

---

## Mô Hình & Toán Học Cốt Lõi

1. **Dữ liệu đầu vào (`data/house_prices.csv`):**
   - **300 mẫu**, gồm 3 đặc trưng: `dien_tich` ($\text{m}^2$), `so_phong_ngu`, `tuoi_nha` (năm) và nhãn mục tiêu `gia_nha` (tỷ VNĐ).
   - Công thức sinh dữ liệu kèm nhiễu chuẩn $\epsilon \sim \mathcal{N}(0, 0.35^2)$:
     $$\text{gia\_nha} = 0.045 \cdot \text{dien\_tich} + 0.40 \cdot \text{so\_phong\_ngu} - 0.06 \cdot \text{tuoi\_nha} + 0.5 + \epsilon$$

2. **Chuẩn hóa Z-score (chỉ tính $\mu, \sigma$ trên tập Train):**
   $$X_{\text{scaled}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

3. **Hàm mất mát (MSE) & Cập nhật Gradient Descent:**
   $$\hat{y} = X_{\text{scaled}} \cdot w + b, \qquad L_{\text{MSE}} = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)^2$$
   $$\frac{\partial L}{\partial w} = \frac{2}{m} X_{\text{scaled}}^T (\hat{y} - y), \qquad \frac{\partial L}{\partial b} = \frac{2}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)$$
   $$w \leftarrow w - \alpha \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \alpha \frac{\partial L}{\partial b}$$

4. **Thước đo đánh giá:** **RMSE**, **MAE**, và **$R^2$ Score**.

---

## Kết Quả Trực Quan Hóa

### 1. Phân tích khám phá dữ liệu (EDA)
![EDA Scatter Plot](outputs/01_eda_scratter.png)

### 2. Chuẩn hóa Z-score (Trước vs Sau)
![Scaling Comparison](outputs/02_scaling_comparison.png)

### 3. Ảnh hưởng của Learning Rate & Train vs Validation Loss
![Learning Curve](outputs/03_learning_curve.png)

### 4. Quá trình hội tụ của Trọng số `w` và Bias `b`
![Weight Trajectory](outputs/04_weight_trajectory.png)

### 5. Đánh giá khách quan trên Tập Test
![Test Evaluation](outputs/05_test_evaluation.png)

---

## Hướng Dẫn Cài Đặt & Chạy

### 1. Cài đặt thư viện cần thiết
```bash
pip install numpy pandas matplotlib scikit-learn
```

### 2. Chạy từng bước hoặc toàn bộ Pipeline
```bash
# Bước 1: Sinh dữ liệu mẫu và chạy EDA
python3 src/generate_data.py
python3 src/eda.py

# Bước 2 (tùy chọn): Kiểm tra chia tập, Z-score và Baseline
python3 src/check_step2.py

# Bước 3: Chạy toàn bộ Pipeline huấn luyện, chọn learning_rate và xuất biểu đồ
python3 main.py

# Bước 4: Đối chiếu kết quả tự code tay với scikit-learn
python3 src/compare_sklearn.py
```
