import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from data_utils import load_data, split_train_val_test, standardize_fit, standardize_transform
from metrics import rmse, r2_score, mae
from model import LinearRegression as ManualLinearRegression

X, y, feature_cols = load_data ("data/house_prices.csv")
X_train, y_train, X_val, y_val, X_test, y_test = split_train_val_test (X, y)

# Phần code tay

mean_train, std_train = standardize_fit(X_train)
X_train_manual = standardize_transform(X_train, mean_train, std_train)
X_test_manual = standardize_transform(X_test, mean_train, std_train)

manual_model = ManualLinearRegression(learning_rate = 0.05, epochs = 1000, tol =1e-7)
manual_model.fit(X_train_manual, y_train)
y_pred_manual = manual_model.predict(X_test_manual)

# Phần code sklearn
scaler = StandardScaler()
X_train_sk = scaler.fit_transform(X_train)
X_test_sk = scaler.transform(X_test)

sk_model = LinearRegression()
sk_model.fit(X_train_sk, y_train)
y_pred_sk = sk_model.predict(X_test_sk)

# So sánh kết quả

print("So sánh kết quả trọng số w , b lần lượt là: ")
print(f"Code tay w= {np.round(manual_model.w,4)}, b= {np.round(manual_model.b,4)}")
print(f"Sklearn   w= {np.round(sk_model.coef_,4)}, b= {np.round(sk_model.intercept_,4)}")

print("So sánh hiệu năng trên tập Test")
print(f"Code tay RMSE: {rmse(y_test,y_pred_manual):.4f}")
print(f"Code tay R2: {r2_score(y_test,y_pred_manual):.4f}")
print(f"Code tay MAE: {mae(y_test,y_pred_manual):.4f}")

print(f"Sklearn   RMSE: {rmse(y_test,y_pred_sk):.4f}")
print(f"Sklearn   R2: {r2_score(y_test,y_pred_sk):.4f}")
print(f"Sklearn   MAE: {mae(y_test,y_pred_sk):.4f}")