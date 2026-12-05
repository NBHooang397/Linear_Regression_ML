

import numpy as np

class LinearRegression:
    def __init__ (self, learning_rate = 0.05, epochs = 1000, tol = 1e-7 , verbose = False) :
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.tol = tol
        self.verbose = verbose

        self.w = None
        self.b = None
        self.train_loss_history = []
        self.val_loss_history = []
        self.w_history = []
        self.b_history = []

    def predict ( self, X):
        """Dự đoán y"""
        return np.dot(X, self.w) + self.b

    def compute_loss(self, y_true, y_pred):
        """Tính loss"""
        return np.mean((y_true - y_pred) ** 2)
    
    def fit (self, X_train, y_train, X_val = None , y_val = None) :
        """Huấn luyện bằng Batch Gradient Decent """
        m, n = X_train.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.train_loss_history = []
        self.val_loss_history = []
        self.w_history = []
        self.b_history = []
        for epoch in range (self.epochs):
            # Tính toán dự đoán
            y_pred = self.predict(X_train)
            
            # Tính loss
            error = y_pred - y_train
            train_loss = self.compute_loss(y_train, y_pred)
            self.train_loss_history.append(train_loss)
            if X_val is not None and y_val is not None:
                y_pred_val = self.predict(X_val)
                val_loss = self.compute_loss(y_val, y_pred_val)
                self.val_loss_history.append(val_loss)
            if epoch > 0 and abs(self.train_loss_history[-2] - train_loss) < self.tol :
                if self.verbose:
                    print(f"Hội tụ sớm tại epoch {epoch} Train MSE: {train_loss:.6f}")
                break
            
            # Tính gradient
            dw = (2/m) * np.dot(X_train.T, error)
            db = (2/m) * np.sum(error)
            
            
            # Cập nhật trọng số
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            self.w_history.append(self.w.copy())
            self.b_history.append(self.b)
            if self.verbose and epoch % 100 == 0 :
                print(f"Epoch {epoch}, Train Loss : {train_loss:.6f}")

        return self