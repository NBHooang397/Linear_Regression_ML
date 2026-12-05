import pandas as pd
import matplotlib.pyplot as plt

# Đọc dữ liệu từ file csv

df=pd.read_csv("data/house_prices.csv")

print("Kích thước dữ liệu (dòng, cột) == ")
print(df.shape)


print("5 dòng đầu tiên của dữ liệu == ")
print(df.head(5))


print("Tổng số lượng giá trị bị thiếu trong mỗi cột == ")
print(df.isna().sum())

print("Bảng thống kê mô tả == ")
print(df.describe(),round(2))

# Vẽ biểu đồ phân tán Scratter Plot
features = [
    ("dien_tich", "Diện tích (m2)"),
    ("so_phong_ngu", "Số phòng ngủ"),
    ("tuoi_nha", "Tuổi nhà (năm)"),
]
fig, axes = plt.subplots (1,3,figsize=(15,4))

for ax, (col,label) in zip (axes,features) :
    # tung là giá nhà hoành là diện tích, số phòng ngủ, tuổi nhà 
    ax.scatter(df[col],df["gia_nha"],alpha =0.6)
    ax.set_title(f"{label} vs Giá nhà",fontsize =16,fontweight="bold")
    ax.set_xlabel(label,fontsize=12)
    ax.set_ylabel("Giá nhà (tỷ VNĐ)",fontsize =12)
    ax.grid(True,  linestyle="--", alpha =0.3)
plt.tight_layout()
output_img = "outputs/01_eda_scratter.png"
plt.savefig(output_img,dpi = 150)
print(f"Đồ thị được lưu tại: {output_img}")