import numpy as np
from data_utils import load_data, split_train_val_test, standardize_fit, standardize_transform
from metrics import rmse, mae, r2_score
from model import LinearRegression

X, y, feature_cols = load_data("data/house_prices.csv")
X_train, y_train, X_val, y_val, X_test, y_test = split_train_val_test(X, y)

mean_train, std_train = standardize_fit(X_train)
X_train_scaled = standardize_transform(X_train, mean_train, std_train)
X_val_scaled = standardize_transform(X_val, mean_train, std_train)

# Huấn luyên model
model = LinearRegression( learning_rate=0.05, epochs = 1000, tol= 1e-7, verbose = True )
model.fit(X_train_scaled, y_train,X_val = X_val_scaled , y_val = y_val)

print ("Trọng số của từng tiêu chí đã tìm được là ")
for name,weight in zip (feature_cols,model.w):
    print (f" Tiêu chí {name:12s} có trọng số tương ứng là {weight:+.4f}")
print (f" b (bias) có giá trị là : {model.b:+.4f}")

# Đánh giá tập val
y_pred_val = model.predict(X_val_scaled)
print (f" Đánh giá trên tập val: ")
print (f" RMSE: {rmse(y_val, y_pred_val):.4f}")
print (f" MAE: {mae(y_val, y_pred_val):.4f}")
print (f" R^2: {r2_score(y_val, y_pred_val):.4f}")

# Dự đoán mẫu

nha_moi = np.array([[120,3,10]],dtype=float)
nha_moi_scaled = standardize_transform(nha_moi,mean_train,std_train)
y_pred_new = model.predict(nha_moi_scaled)
print (f" Dự đoán giá nhà mới: {y_pred_new[0]:.4f} (tỷ VNĐ)")