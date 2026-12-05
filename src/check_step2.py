from numpy import dtype
import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data, split_train_val_test, standardize_fit, standardize_transform
from metrics import rmse, mae, r2_score

# Tải và chia dữ liệu
X, y, feature_cols = load_data("data/house_prices.csv")
X_train,y_train, X_val, y_val, X_test, y_test = split_train_val_test(X,y)

print(f"Kích thước cuả tập lần lượt của tập Train là : {X_train.shape}")
print(f"Kích thước cuả tập lần lượt của tập Validation là : {X_val.shape}")
print(f"Kích thước cuả tập lần lượt của tập Test là : {X_test.shape}")

mean_train, std_train = standardize_fit(X_train)
X_train_scale = standardize_transform(X_train, mean_train, std_train)
X_val_scale = standardize_transform(X_val, mean_train, std_train)
X_test_scale = standardize_transform(X_test, mean_train, std_train)

print ("Mean sau khi chuẩn hoá (Train): ", np.round (np.mean(X_train_scale,axis = 0),4))
print ("Std sau khi chuẩn hoá (Train): ", np.round (np.std(X_train_scale,axis = 0),4))


# Tính mốc baseline của tập val
y_pred_baseline = np.full_like ( y_val, np.mean(y_train),dtype = float)
print (" Mốc baseline trên tập validation ")

print (f" Giá trị trung bình trên tập train là:{np.mean(y_train):.2f} ")
print (f" Sai số RMSE của baseline trên tập validation là: {rmse(y_val,y_pred_baseline):.4f} ")
print (f" Sai số MAE của baseline trên tập validation là: {mae(y_val,y_pred_baseline):.4f} ")
print (f" Sai số R2 của baseline trên tập validation là: {r2_score(y_val,y_pred_baseline):.4f} ")

fig, axes = plt.subplots(1,2,figsize =(12,4))
axes[0].boxplot(X_train, tick_labels=feature_cols)
axes[0].set_title("Trước chuẩn hóa Z-score (Lệch thang đo)")
axes[0].set_ylabel("Giá trị gốc")
axes[0].grid(True, linestyle="--", alpha=0.4)

axes[1].boxplot(X_train_scale, tick_labels=feature_cols)     
axes[1].set_title("Sau chuẩn hóa Z-score (Cùng thang đo)")
axes[1].set_ylabel("Giá trị đã chuẩn hóa")
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("outputs/02_scaling_comparison.png", dpi=150)
print("\nĐã lưu biểu đồ so sánh chuẩn hóa tại: outputs/02_scaling_comparison.png")