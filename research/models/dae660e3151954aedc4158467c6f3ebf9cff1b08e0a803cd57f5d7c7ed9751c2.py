import math

def parse_iso_date(d_str):
    parts = d_str.split('T')[0].split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_days(y, m, d):
    return y * 365 + m * 30 + d

class Model:
    def __init__(self, case):
        self.base = case['base']
        self.target = case['target']
        self.horizon = case['horizon']
        self.dates = case['dates']
        self.prices = case['prices']
        
        # Fit model using only available information at origin
        self._fit()

    def _fit(self):
        n = len(self.prices)
        if n < 30:
            # Fallback for insufficient data
            self.last_price = self.prices[-1] if n > 0 else 1.0
            self.drift = 0.0
            self.residual_coefs = []
            self.mean_vol = 0.0
            self.p90_vol = 1.0
            return

        self.last_price = self.prices[-1]
        
        # Calculate log returns
        rets = []
        for i in range(1, n):
            p_prev = self.prices[i-1]
            p_curr = self.prices[i]
            if p_prev > 0 and p_curr > 0:
                rets.append(math.log(p_curr / p_prev))
            else:
                rets.append(0.0)

        # Rolling volatilities (30D, 90D)
        vols = []
        window_30 = 30
        for i in range(len(rets)):
            start = max(0, i - window_30 + 1)
            chunk = rets[start:i+1]
            mean_c = sum(chunk) / len(chunk)
            var_c = sum((x - mean_c) ** 2 for x in chunk) / max(1, len(chunk) - 1)
            vols.append(math.sqrt(var_c))

        if vols:
            sorted_vols = sorted(vols)
            self.mean_vol = sum(vols) / len(vols)
            self.p90_vol = sorted_vols[int(0.9 * (len(sorted_vols) - 1))]
        else:
            self.mean_vol = 0.0
            self.p90_vol = 1.0

        # Compute a simple linear trend over the last 90 days for baseline
        trend_window = min(90, n)
        recent_prices = self.prices[-trend_window:]
        self.drift = (recent_prices[-1] - recent_prices[0]) / max(1, trend_window - 1)
        
        # Ridge regression on engineered features to predict future return or residual
        # Features: [momentum_30, momentum_90, current_volatility]
        X = []
        y = []
        for i in range(90, n - 1):
            p_i = self.prices[i]
            p_prev_30 = self.prices[i - 30]
            p_prev_90 = self.prices[i - 90]
            mom_30 = math.log(p_i / p_prev_30) if p_prev_30 > 0 else 0.0
            mom_90 = math.log(p_i / p_prev_90) if p_prev_90 > 0 else 0.0
            vol_i = vols[i-1] if i-1 < len(vols) else self.mean_vol
            
            # Target is the actual subsequent return over baseline trend
            actual_next_ret = math.log(self.prices[i+1] / p_i) if p_i > 0 else 0.0
            X.append([1.0, mom_30, mom_90, vol_i])
            y.append(actual_next_ret)

        # Closed-form Ridge Regression: w = (X^T X + lambda I)^-1 X^T y
        # If not enough training points, default to zero coefficients
        if len(X) > 5:
            num_features = 4
            XtX = [[0.0] * num_features for _ in range(num_features)]
            Xty = [0.0] * num_features
            
            # L2 regularization strength
            lambd = 1.0

            for row, target_val in zip(X, y):
                for j in range(num_features):
                    Xty[j] += row[j] * target_val
                    for k in range(num_features):
                        XtX[j][k] += row[j] * row[k]

            for j in range(num_features):
                XtX[j][j] += lambd

            # Simple Gaussian elimination to solve XtX w = Xty
            self.residual_coefs = self._solve_linear_system(XtX, Xty)
        else:
            self.residual_coefs = [0.0, 0.0, 0.0, 0.0]

    def _solve_linear_system(self, A, b):
        n = len(b)
        # Augment matrix
        M = [A[i] + [b[i]] for i in range(n)]
        
        for i in range(n):
            # Pivot
            max_row = i
            for r in range(i + 1, n):
                if abs(M[r][i]) > abs(M[max_row][i]):
                    max_row = r
            M[i], M[max_row] = M[max_row], M[i]
            
            if abs(M[i][i]) < 1e-12:
                continue
                
            for r in range(i + 1, n):
                factor = M[r][i] / M[i][i]
                for c in range(i, n + 1):
                    M[r][c] -= factor * M[i][c]
                    
        # Back substitution
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            if abs(M[i][i]) < 1e-12:
                x[i] = 0.0
                continue
            val = M[i][n]
            for c in range(i + 1, n):
                val -= M[i][c] * x[c]
            x[i] = val / M[i][i]
        return x

    def predict(self, case):
        horizon = case['horizon']
        days_ahead = 180 if horizon == '6M' else 365
        
        n = len(self.prices)
        if n < 30:
            return float(self.last_price)

        # Compute latest features
        p_i = self.last_price
        p_prev_30 = self.prices[-30] if n >= 30 else self.prices[0]
        p_prev_90 = self.prices[-90] if n >= 90 else self.prices[0]
        mom_30 = math.log(p_i / p_prev_30) if p_prev_30 > 0 else 0.0
        mom_90 = math.log(p_i / p_prev_90) if p_prev_90 > 0 else 0.0
        
        # Recent volatility
        window_30 = 30
        recent_rets = []
        for i in range(max(1, n - window_30), n):
            p_prev = self.prices[i-1]
            p_curr = self.prices[i]
            if p_prev > 0 and p_curr > 0:
                recent_rets.append(math.log(p_curr / p_prev))
        if recent_rets:
            mean_r = sum(recent_rets) / len(recent_rets)
            current_vol = math.sqrt(sum((x - mean_r)**2 for x in recent_rets) / max(1, len(recent_rets)-1))
        else:
            current_vol = self.mean_vol

        # Predict daily expected return using ridge coefficients
        c = self.residual_coefs
        if len(c) == 4:
            predicted_daily_ret = c[0] + c[1] * mom_30 + c[2] * mom_90 + c[3] * current_vol
        else:
            predicted_daily_ret = 0.0

        # Regime-conditioned volatility shrinkage anchor
        # If current volatility exceeds the 90th percentile, shrink prediction towards zero drift (random walk)
        if current_vol > self.p90_vol and self.p90_vol > 0:
            shrinkage_factor = self.p90_vol / current_vol
            predicted_daily_ret *= shrinkage_factor

        # Prevent extreme out-of-sample drift blowups
        max_daily_ret = 0.002
        if predicted_daily_ret > max_daily_ret:
            predicted_daily_ret = max_daily_ret
        elif predicted_daily_ret < -max_daily_ret:
            predicted_daily_ret = -max_daily_ret

        # Compound return over the horizon
        projected_price = p_i * math.exp(predicted_daily_ret * days_ahead)
        
        return float(projected_price)

def predict(case):
    model = Model(case)
    return model.predict(case)
