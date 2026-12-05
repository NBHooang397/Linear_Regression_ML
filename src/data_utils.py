import numpy as np 
import pandas as pd

def load_data ( csv_path ) :
    """ Đọc file csv và xuất ra dữ liệu đặc trưng """
    df = pd.read_csv (csv_path)
    feature_cols = ["dien_tich", "so_phong_ngu", "tuoi_nha"]
    X = df[feature_cols].to_numpy( dtype = float)
    y = df["gia_nha"].to_numpy( dtype = float)

    return X, y,  feature_cols


def split_train_val_test(X, y, train_ratio= 0.7, val_ratio = 0.15, seed=42) :
    """ Xáo trộn ngẫu nhiên và chia dữ liệu thành 3 tập"""
    np.random.seed(seed)
    m = len(X)
    indices = np.random.permutation(m)
    n_train = int(m * train_ratio)
    n_val = int(m * val_ratio)
    n_test = m - n_train - n_val

    train_idx = indices [:n_train]
    val_idx = indices [n_train : n_train + n_val]
    test_idx = indices [n_train + n_val : ]

    return (
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        X[test_idx], y[test_idx],
    )

def standardize_fit (X_train) :
    """
    Tính toán mean và std 
    """
    mean = np.mean(X_train,axis = 0)
    std = np.std(X_train,axis = 0)
    return mean , std

def standardize_transform (X, mean, std ) :
    """ Chuẩn hoá dữ liệu với tập mean,std của train"""
    return (X -mean) /std