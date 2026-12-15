import math
from datetime import datetime

class SimpleTree:
    def __init__(self, max_depth=1):
        self.max_depth = max_depth
        self.split_idx = None
        self.split_val = None
        self.left_val = 0.0
        self.right_val = 0.0

    def fit(self, X, y):
        if not X or not y:
            return
        n_samples = len(X)
        n_features = len(X[0])
        
        best_var = 0
        best_val = 0.0
        min_var_val = float('inf')
        
        for f in range(n_features):
            vals = sorted(list(set(row[f] for row in X)))
            for i in range(len(vals) - 1):
                split = (vals[i] + vals[i+1]) / 2.0
                left_y = [y[j] for j in range(n_samples) if X[j][f] <= split]
                right_y = [y[j] for j in range(n_samples) if X[j][f] > split]
                if not left_y or not right_y:
                    continue
                var = (len(left_y)*self._variance(left_y) + len(right_y)*self._variance(right_y)) / n_samples
                if var < min_var_val:
                    min_var_val = var
                    best_var = f
                    best_val = split
                    
        self.split_idx = best_var
        self.split_val = best_val
        
        left_y = [y[j] for j in range(n_samples) if X[j][best_var] <= best_val]
        right_y = [y[j] for j in range(n_samples) if X[j][best_var] > best_val]
        
        self.left_val = sum(left_y) / len(left_y) if left_y else sum(y)/n_samples
        self.right_val = sum(right_y) / len(right_y) if right_y else sum(y)/n_samples

    def _variance(self, arr):
        if not arr:
            return 0.0
        mean = sum(arr) / len(arr)
        return sum((x - mean) ** 2 for x in arr) / len(arr)

    def predict_row(self, row):
        if self.split_idx is None:
            return self.left_val
        if row[self.split_idx] <= self.split_val:
            return self.left_val
        else:
            return self.right_val

class PurePythonGBR:
    def __init__(self, max_depth=1, n_estimators=50, learning_rate=0.03):
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.trees = []
        self.base_val = 0.0

    def fit(self, X, y):
        if not y:
            return
        self.base_val = sum(y) / len(y)
        residuals = [val - self.base_val for val in y]
        
        for _ in range(self.n_estimators):
            tree = SimpleTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            self.trees.append(tree);
            preds = [tree.predict_row(row) for row in X]
            residuals = [res - self.learning_rate * p for res, p in zip(residuals, preds)]

    def predict(self, X):
        results = []
        for row in X:
            pred = self.base_val
            for tree in self.trees:
                pred += self.learning_rate * tree.predict_row(row)
            results.append(pred)
        return results

def predict(case):
    dates = case['dates']
    prices = case['prices']
    horizon = case['horizon']
    
    n = len(prices)
    if n < 30:
        return float(prices[-1])
    
    horizon_days = 126 if horizon == '6M' else 21
    
    # Prepare features (lag returns, rolling volatility, trend)
    X = []
    y = []
    
    for i in range(20, n - horizon_days):
        p_curr = prices[i]
        p_prev = prices[i-1]
        ret1 = (p_curr - p_prev) / p_prev
        ret5 = (p_curr - prices[i-5]) / prices[i-5]
        ret20 = (p_curr - prices[i-20]) / prices[i-20]
        
        # Linear drift target over horizon
        future_price = prices[i + horizon_days]
        drift_target = p_curr * (1.0 + (ret20 / 20.0) * horizon_days)
        residual = future_price - drift_target
        
        X.append([ret1, ret5, ret20])
        y.append(residual)
        
    if len(X) < 10:
        # Fallback to pure drift if insufficient history
        p_curr = prices[-1]
        ret20 = (p_curr - prices[-20]) / prices[-20] if n >= 20 else 0.0
        return float(p_curr * (1.0 + (ret20 / 20.0) * horizon_days))
        
    gbr = PurePythonGBR(max_depth=1, n_estimators=50, learning_rate=0.03)
    gbr.fit(X, y)
    
    p_curr = prices[-1]
    ret1 = (p_curr - prices[-2]) / prices[-2]
    ret5 = (p_curr - prices[-5]) / prices[-5]
    ret20 = (p_curr - prices[-20]) / prices[-20]
    
    drift_pred = p_curr * (1.0 + (ret20 / 20.0) * horizon_days)
    res_pred = gbr.predict([[ret1, ret5, ret20]])[0]
    
    xgb_weight = 0.25
    final_pred = drift_pred + xgb_weight * res_pred
    
    return max(0.01, float(final_pred))
