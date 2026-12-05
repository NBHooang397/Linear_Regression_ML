from numpy import size
import numpy as np
import pandas as pd

#  Cố định seed 
np.random.seed(42)
#  Số mẫu
n_examples = 300

# Sinh nội dung 3 cột đặc trưng

dien_tich = np.random.uniform(10,200,size = n_examples)
so_phong_ngu = np.random.randint(1,10, size = n_examples)
tuoi_nha = np.random.uniform(0,50, size = n_examples)

# Độ nhiễu 
nhieu = np.random.normal ( loc = 0.0, scale = 0.35, size = n_examples)

# Công thức tính gía nhà
gia_nha = 0.045* dien_tich + 0.40 * so_phong_ngu - 0.06 * tuoi_nha + 0.5 + nhieu

# Đưa vào bảng dataframe , làm tròn 2 chữ số
df = pd.DataFrame({
    "dien_tich": np.round(dien_tich,2),
    "so_phong_ngu": np.round(so_phong_ngu,2),
    "tuoi_nha": np.round(tuoi_nha,2),
    "gia_nha": np.round(gia_nha,2),
})

# Xuẩt ra file csv
output_path = "data/house_prices.csv"
df.to_csv(output_path,index= False,encoding = "utf-8")

print(f"Đã tạo dữ liệu thành công với {len(df)} dòng dữ liệu tại đường dẫn : {output_path}")