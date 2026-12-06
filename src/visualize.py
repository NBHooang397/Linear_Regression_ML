import numpy as np
import matplotlib.pyplot as plt


def plot_learning_curves (lr_histories, best_model, output_path = "outputs/03_learning_curve.png") :
    """ 2 biểu đồ:
    Bên trái: So sánh train_loss với learning rate khác nhau
    Bên ohaỉ: train_loss và learning rate của mô hình tốt nhất
    """
    fig, axes = plt.subplots(1,2,figsize=(14,5))

    # Hình trái:
    for lr,loss_hist in lr_histories.items():
       epochs_to_plot = min(len(loss_hist),200)
       axes[0].plot(range(epochs_to_plot), loss_hist[:epochs_to_plot], label=f"LR={lr}")
    
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Training Loss")
    axes[0].set_title("Ảnh hưởng của learning rate đến MSE LOSS")
    axes[0].set_ylim(0, 45)                   # Giữ khung nhìn ổn định nếu có lr bị phân kỳ
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Hình phải:
    epochs_range = range(len(best_model.train_loss_history))
    axes[1].plot(epochs_range, best_model.train_loss_history, label="Train Loss")               # TODO: lịch sử loss tập Train
    axes[1].plot(epochs_range, best_model.val_loss_history, label="Validation Loss", linestyle="--")  # TODO: lịch sử loss tập Val
    axes[1].set_title(f"Train vs Validation Loss (lr = {best_model.learning_rate})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Đã lưu biểu đồ Learning Curve tại: {output_path}")

def plot_weight_trajectory(model, feature_cols, output_path="outputs/04_weight_trajectory.png"):
    """Vẽ quá trình hội tụ của trọng số w và bias b qua từng epoch."""
    w_hist = np.array(model.w_history)        # Shape: (số_epoch, n_features)
    b_hist = np.array(model.b_history)
    epochs_range = range(len(w_hist))          

    plt.figure(figsize=(10, 5))
    for i, col in enumerate(feature_cols):
        plt.plot(epochs_range, w_hist[:, i], label=f"w ({col})") 

    plt.plot(epochs_range, b_hist, label="b (bias)", linestyle="--", color="black")
    plt.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    plt.title("Quá trình hội tụ của Trọng số (w) và Bias (b) qua từng Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Giá trị tham số (trên dữ liệu đã chuẩn hóa)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Đã lưu biểu đồ Weight Trajectory tại: {output_path}")

def plot_test_evaluation(y_test, y_pred_test, output_path="outputs/05_test_evaluation.png"):
    """Vẽ Actual vs Predicted và Residual Plot trên tập Test."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Hình trái: Actual vs Predicted ---
    axes[0].scatter(y_test, y_pred_test, alpha=0.7)
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", label="Đường lý tưởng (y = y_hat)")
    axes[0].set_title("Tập Test: Giá thực tế vs Giá dự đoán")
    axes[0].set_xlabel("Giá thực tế (tỷ VNĐ)")
    axes[0].set_ylabel("Giá dự đoán (tỷ VNĐ)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # --- Hình phải: Residual Plot ---
    residuals = y_test - y_pred_test                    
    axes[1].scatter(y_pred_test, residuals, alpha=0.7, color="teal")
    axes[1].axhline(0, color="red", linestyle="--")                
    axes[1].set_title("Tập Test: Biểu đồ phần dư (Residual Plot)")
    axes[1].set_xlabel("Giá dự đoán (tỷ VNĐ)")
    axes[1].set_ylabel("Sai số (Thực tế - Dự đoán)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Đã lưu biểu đồ đánh giá Tập Test tại: {output_path}")