import numpy as np

# ==========================================
# PHẦN 1: TỰ XÂY DỰNG LỚP LINEAR REGRESSION
# ==========================================
class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000, verbose=False):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.verbose = verbose
        self.w = None
        self.b = None
        self.loss_history = []  # Lưu lịch sử loss để theo dõi quá trình học

    def predict(self, X):
        # Công thức: y_hat = X . w + b
        return np.dot(X, self.w) + self.b

    def compute_loss(self, y_true, y_pred):
        # Hàm mất mát MSE: (1/m) * sum((y_true - y_pred)^2)
        return np.mean((y_true - y_pred) ** 2)

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0

        for epoch in range(self.epochs):
            # 1. Tính giá trị dự đoán
            y_pred = self.predict(X)

            # 2. Tính sai số (error = y_pred - y)
            error = y_pred - y

            # 3. Tính đạo hàm riêng (Gradient) theo MSE
            dw = (2 / m) * np.dot(X.T, error)
            db = (2 / m) * np.sum(error)

            # 4. Cập nhật trọng số w và bias b bằng Gradient Descent
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            # 5. Tính và lưu lại MSE Loss hiện tại
            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)

            # In tiến trình học nếu verbose=True
            if self.verbose and (epoch % 100 == 0 or epoch == self.epochs - 1):
                print(f"Epoch {epoch:4d} | MSE Loss: {loss:.6f}")


# ==========================================
# PHẦN 2: TỰ VIẾT HÀM CHUẨN HÓA DỮ LIỆU (Z-SCORE)
# ==========================================
def standardize_fit_transform(X):
    """Tính mean, std trên tập train và chuẩn hóa X."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    X_scaled = (X - mean) / std
    return X_scaled, mean, std

def standardize_transform(X, mean, std):
    """Chuẩn hóa dữ liệu mới bằng mean, std của tập train."""
    return (X - mean) / std


# ==========================================
# PHẦN 3: BỘ DỮ LIỆU MẪU DỰ ĐOÁN GIÁ NHÀ
# ==========================================
# Các cột đặc trưng X: [Diện tích (m2), Số phòng ngủ, Tuổi nhà (năm)]
X_train = np.array([
    [50,  1, 15],
    [60,  2, 10],
    [75,  2,  8],
    [80,  3, 12],
    [95,  3,  5],
    [110, 3,  4],
    [120, 4,  6],
    [140, 4,  2],
    [160, 5,  1],
    [180, 5,  0]
], dtype=float)

# Nhãn đầu ra y: Giá nhà thực tế (tỷ VNĐ)
y_train = np.array([
    2.4, 3.1, 3.9, 4.0, 5.2, 5.9, 6.4, 7.6, 8.8, 9.8
], dtype=float)

# Chuẩn hóa dữ liệu đầu vào trước khi đưa vào Gradient Descent
X_train_scaled, mean_X, std_X = standardize_fit_transform(X_train)


# ==========================================
# PHẦN 4: HUẤN LUYỆN VÀ DỰ ĐOÁN THỰC TẾ
# ==========================================
print("--- BẮT ĐẦU HUẤN LUYỆN ---")
model = LinearRegression(learning_rate=0.05, epochs=1000, verbose=True)
model.fit(X_train_scaled, y_train)

print("\n--- THAM SỐ TỐI ƯU TÌM ĐƯỢC ---")
print(f"Trọng số w (trên dữ liệu đã chuẩn hóa): {np.round(model.w, 4)}")
print(f"Hệ số tự do b: {model.b:.4f}")

# Dự đoán thử một căn nhà mới: 100 m2, 3 phòng ngủ, 5 năm tuổi
nha_moi = np.array([[100, 3, 5]], dtype=float)
nha_moi_scaled = standardize_transform(nha_moi, mean_X, std_X)

gia_du_doan = model.predict(nha_moi_scaled)[0]
print(f"\nDự đoán giá căn nhà (100m2, 3 phòng ngủ, 5 năm tuổi): {gia_du_doan:.2f} tỷ VNĐ")