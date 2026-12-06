import numpy as np
from src.data_utils import load_data, split_train_val_test, standardize_fit, standardize_transform
from src.metrics import rmse, mae, r2_score
from src.model import LinearRegression
from src.visualize import plot_learning_curves, plot_weight_trajectory, plot_test_evaluation


def main():
    # 1. Tải và chia dữ liệu (Train 70% / Val 15% / Test 15%)
    X, y, feature_cols = load_data("data/house_prices.csv")
    X_train, y_train, X_val, y_val, X_test, y_test = split_train_val_test(X, y)

    # 2. Chuẩn hóa Z-score (CHỈ fit trên tập Train)
    mean_train, std_train = standardize_fit(X_train)
    X_train_scaled = standardize_transform(X_train, mean_train, std_train)
    X_val_scaled = standardize_transform(X_val, mean_train, std_train)
    X_test_scaled = standardize_transform(X_test, mean_train, std_train)   
    # 3. Thử nghiệm 3 mức learning_rate trên tập Train/Val
    learning_rates = [0.005, 0.05, 1.05]
    lr_histories = {}
    best_model = None
    best_val_loss = np.inf
    best_lr = None
    for lr in learning_rates:
        temp_model = LinearRegression(learning_rate=lr, epochs=1000, tol=1e-7, verbose=False)
        temp_model.fit(X_train_scaled, y_train,X_val= X_val_scaled, y_val= y_val)
        lr_histories[lr] = temp_model.train_loss_history
        final_val_loss = temp_model.val_loss_history[-1]
        if np.isfinite(final_val_loss)and final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_model = temp_model
            best_lr = lr
        print(f"LR {lr}")    



    # 4. MỞ KÉT SẮT TẬP TEST: Đánh giá khách quan 1 lần duy nhất
    y_pred_test = best_model.predict(X_test_scaled)
    print("\n=== KẾT QUẢ CUỐI CÙNG TRÊN TẬP TEST ===")
    print(f"Test RMSE: {rmse(y_test, y_pred_test):.4f} tỷ VNĐ")
    print(f"Test MAE : {mae(y_test, y_pred_test):.4f} tỷ VNĐ")
    print(f"Test R2  : {r2_score(y_test, y_pred_test):.4f}")

    # 6. Xuất 3 biểu đồ chứng minh
    plot_learning_curves(lr_histories, best_model)
    plot_weight_trajectory(best_model, feature_cols)
    plot_test_evaluation(y_test, y_pred_test)


if __name__ == "__main__":
    main()