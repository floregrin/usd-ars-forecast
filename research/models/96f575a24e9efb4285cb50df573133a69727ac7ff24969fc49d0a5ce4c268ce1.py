import math

def parse_date(d_str):
    return [int(x) for x in d_str.split('T')[0].split('-')]

def date_to_days(y, m, d):
    return y * 365 + m * 30 + d

class SimpleGradientBoostedTree:
    def __init__(self, n_estimators=10, max_depth=3, lr=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.trees = []

    def fit(self, X, y):
        self.base_pred = sum(y) / len(y) if y else 0.0
        residuals = [val - self.base_pred for val in y]
        
        for _ in range(self.n_estimators):
            tree = SimpleDecisionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            preds = tree.predict_all(X)
            residuals = [res - self.lr * p for res, p in zip(residuals, preds)]
            self.trees.append(tree)

    def predict(self, x):
        pred = self.base_pred
        for tree in self.trees:
            pred += self.lr * tree.predict(x)
        return pred

class SimpleDecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.feature_idx = None
        self.split_val = None
        self.left = None
        self.right = None
        self.val = None

    def fit(self, X, y, depth=0):
        if not X or not y:
            self.val = 0.0
            return
        if depth >= self.max_depth or len(X) <= 2:
            self.val = sum(y) / len(y)
            return

        best_gain = -1.0
        best_feat = None
        best_val = None
        n_features = len(X[0])
        base_var = self._variance(y)

        for f in range(n_features):
            vals = sorted(list(set(row[f] for row in X)))
            for i in range(len(vals) - 1):
                s_val = (vals[i] + vals[i+1]) / 2.0
                left_y = [y[j] for j in range(len(X)) if X[j][f] <= s_val]
                right_y = [y[j] for j in range(len(X)) if X[j][f] > s_val]
                if not left_y or not right_y:
                    continue
                gain = base_var - (len(left_y)*self._variance(left_y) + len(right_y)*self._variance(right_y)) / len(y)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_val = s_val

        if best_gain <= 0.0:
            self.val = sum(y) / len(y)
            return

        self.feature_idx = best_feat
        self.split_val = best_val
        left_idx = [j for j in range(len(X)) if X[j][best_feat] <= best_val]
        right_idx = [j for j in range(len(X)) if X[j][best_feat] > best_val]
        
        self.left = SimpleDecisionTree(self.max_depth)
        self.left.fit([X[j] for j in left_idx], [y[j] for j in left_idx], depth + 1)
        
        self.right = SimpleDecisionTree(self.max_depth)
        self.right.fit([X[j] for j in right_idx], [y[j] for j in right_idx], depth + 1)

    def _variance(self, y):
        if not y: return 0.0
        mean = sum(y) / len(y)
        return sum((v - mean) ** 2 for v in y) / len(y)

    def predict(self, x):
        if self.val is not None:
            return self.val
        if x[self.feature_idx] <= self.split_val:
            return self.left.predict(x)
        else:
            return self.right.predict(x)

    def predict_all(self, X):
        return [self.predict(x) for x in X]

def predict(case):
    dates = case['dates']
    prices = case['prices']
    horizon = case['horizon']
    
    n = len(prices)
    if n == 0:
        return 100.0
        
    last_price = prices[-1]
    if n < 30:
        return float(last_price)

    returns = []
    for i in range(1, n):
        r = math.log(prices[i] / prices[i-1]) if prices[i-1] > 0 else 0.0
        returns.append(r)

    ma_short = sum(prices[-10:]) / min(n, 10)
    ma_long = sum(prices[-30:]) / min(n, 30)
    vol = math.sqrt(sum((r - sum(returns[-30:]) / min(len(returns), 30))**2 for r in returns[-30:]) / min(len(returns), 30)) if len(returns) >= 30 else 0.01
    momentum = math.log(prices[-1] / prices[max(0, n - 60)]) if n >= 60 else 0.0

    X = []
    y = []
    lookback = 30
    for i in range(lookback, n - 1):
        p_window = prices[i-lookback:i]
        m_short = sum(p_window[-10:]) / 10
        m_long = sum(p_window) / lookback
        r_sub = returns[i-lookback:i]
        v_sub = math.sqrt(sum((x - sum(r_sub)/len(r_sub))**2 for x in r_sub) / len(r_sub))
        mom = math.log(prices[i] / prices[i-lookback])
        
        X.append([m_short / m_long, v_sub, mom])
        fut_ret = math.log(prices[i+1] / prices[i])
        y.append(fut_ret)

    xgb_weight = 0.30 if horizon == '6M' else 0.25
    lin_weight = 1.0 - xgb_weight

    lin_pred_ret = (ma_short / ma_long - 1.0) * 0.1 + momentum * 0.05
    
    xgb_pred_ret = 0.0
    if len(X) >= 10:
        gbt = SimpleGradientBoostedTree(n_estimators=5, max_depth=2, lr=0.1)
        gbt.fit(X, y)
        current_feat = [ma_short / ma_long, vol, momentum]
        xgb_pred_ret = gbt.predict(current_feat)
    else:
        xgb_pred_ret = lin_pred_ret

    combined_ret = lin_weight * lin_pred_ret + xgb_weight * xgb_pred_ret
    
    horizon_days = 180 if horizon == '6M' else 30
    scale_factor = math.sqrt(horizon_days / 30.0)
    final_ret = combined_ret * scale_factor
    
    predicted_price = last_price * math.exp(final_ret)
    if predicted_price <= 0:
        predicted_price = last_price * 0.99
        
    return float(predicted_price)
