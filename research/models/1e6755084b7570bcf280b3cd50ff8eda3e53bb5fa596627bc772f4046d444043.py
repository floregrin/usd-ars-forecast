import math

def parse_date(d_str):
    parts = d_str.split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_days(y, m, d):
    return y * 365 + m * 30 + d

class RidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.w = []
        self.b = 0.0

    def fit(self, X, y):
        if not X or not X[0]:
            return
        n_samples = len(X)
        n_features = len(X[0])
        
        # Add bias feature
        X_b = [[1.0] + row for row in X]
        n_feats_b = n_features + 1
        
        # X^T X + alpha * I
        XtX = [[0.0] * n_feats_b for _ in range(n_feats_b)]
        for i in range(n_feats_b):
            XtX[i][i] = self.alpha
        XtX[0][0] = 0.0 # Do not penalize bias

        for row in X_b:
            for i in range(n_feats_b):
                for j in range(n_feats_b):
                    XtX[i][j] += row[i] * row[j]

        # X^T y
        Xty = [0.0] * n_feats_b
        for k, row in enumerate(X_b):
            for i in range(n_feats_b):
                Xty[i] += row[i] * y[k]

        # Solve via Gaussian elimination
        # Augmented matrix
        aug = [XtX[i] + [Xty[i]] for i in range(n_feats_b)]
        
        for i in range(n_feats_b):
            # Pivot
            max_row = i
            for r in range(i + 1, n_feats_b):
                if abs(aug[r][i]) > abs(aug[max_row][i]):
                    max_row = r
            aug[i], aug[max_row] = aug[max_row], aug[i]
            
            if abs(aug[i][i]) < 1e-12:
                continue
                
            div = aug[i][i]
            for c in range(i, n_feats_b + 1):
                aug[i][c] /= div
                
            for r in range(n_feats_b):
                if r != i:
                    factor = aug[r][i]
                    for c in range(i, n_feats_b + 1):
                        aug[r][c] -= factor * aug[i][c]
                        
        sol = [aug[i][n_feats_b] for i in range(n_feats_b)]
        self.b = sol[0]
        self.w = sol[1:]

    def predict(self, x):
        pred = self.b
        for i in range(len(self.w)):
            pred += self.w[i] * x[i]
        return pred

def predict(case):
    dates = case["dates"]
    prices = case["prices"]
    horizon = case["horizon"]
    
    n = len(prices)
    if n < 30:
        return float(prices[-1])
        
    horizon_days = 90 if horizon == "3M" else 180
    
    # Build features and targets for historical data
    # Features: lagging returns, moving average ratios, volatility proxies
    X = []
    y = []
    
    lookback_window = 60
    for i in range(lookback_window, n - horizon_days):
        p_now = prices[i]
        p_past1 = prices[i - 10]
        p_past2 = prices[i - 30]
        p_past3 = prices[i - 60]
        
        ret1 = (p_now - p_past1) / p_past1
        ret2 = (p_now - p_past2) / p_past2
        ret3 = (p_now - p_past3) / p_past3
        
        # Volatility
        returns = []
        for j in range(i - 20, i):
            if prices[j] > 0:
                returns.append((prices[j+1] - prices[j]) / prices[j])
        vol = 0.0
        if returns:
            mean_r = sum(returns) / len(returns)
            vol = math.sqrt(sum((r - mean_r)**2 for r in returns) / len(returns))
            
        target = prices[i + horizon_days]
        
        X.append([ret1, ret2, ret3, vol, float(p_now)])
        y.append(float(target))
        
    if len(X) < 10:
        # Fallback to simple drift
        return float(prices[-1])
        
    # Train ridge regression
    model = RidgeRegression(alpha=10.0)
    model.fit(X, y)
    
    # Build latest feature vector
    p_now = prices[-1]
    p_past1 = prices[-10]
    p_past2 = prices[-30]
    p_past3 = prices[-60]
    
    ret1 = (p_now - p_past1) / p_past1
    ret2 = (p_now - p_past2) / p_past2
    ret3 = (p_now - p_past3) / p_past3
    
    returns = []
    for j in range(n - 21, n - 1):
        if prices[j] > 0:
            returns.append((prices[j+1] - prices[j]) / prices[j])
    vol = 0.0
    if returns:
        mean_r = sum(returns) / len(returns)
        vol = math.sqrt(sum((r - mean_r)**2 for r in returns) / len(returns))
        
    x_latest = [ret1, ret2, ret3, vol, float(p_now)]
    pred = model.predict(x_latest)
    
    # Guardrails: prevent extreme economic divergences while allowing unbiased trend capture
    max_up = p_now * 1.5
    max_down = p_now * 0.5
    if pred > max_up:
        pred = max_up
    if pred < max_down:
        pred = max_down
        
    return float(pred)
