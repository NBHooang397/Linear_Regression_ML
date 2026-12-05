import numpy as np

def mse (y_true, y_pred) :
    """Mean Squared Error"""
    return np.mean((y_true - y_pred) ** 2 )

def rmse (y_true, y_pred) :
    """Root Mean Squared Error"""
    return np.sqrt(mse(y_true, y_pred))

def mae (y_true, y_pred) :
    """Mean Absolute Error"""
    return np.mean(np.abs(y_pred - y_true))

def r2_score (y_true, y_pred) :
    """Hệ số xác định """
    return  1.0 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2) 
