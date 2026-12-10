import math

def parse_date(d_str):
    parts = d_str.split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_days(y, m, d):
    return y * 365 + m * 30 + d

def mean(lst):
    if not lst:
        return 0.0
    return sum(lst) / len(lst)

def stdev(lst):
    if len(lst) < 2:
        return 0.0
    m = mean(lst)
    var = sum((x - m) ** 2 for x in lst) / (len(lst) - 1)
    return math.sqrt(max(0.0, var))

class Model:
    def __init__(self, horizon):
        self.horizon = horizon
        self.horizon_days = 182 if horizon == '6M' else 365

    def fit_predict(self, dates, prices):
        n = len(prices)
        if n < 30:
            return prices[-1]
        
        # Compute daily log returns for volatility and trend estimation
        log_returns = []
        for i in range(1, n):
            r = math.log(prices[i] / prices[i-1])
            log_returns.append(r)
        
        recent_vol = stdev(log_returns[-30:])
        recent_trend = mean(log_returns[-10:])
        
        # Linear regression slope over last 60 days
        window = min(60, n)
        x_vals = list(range(window))
        y_vals = prices[-window:]
        mx = mean(x_vals)
        my = mean(y_vals)
        num = sum((x_vals[i] - mx) * (y_vals[i] - my) for i in range(window))
        den = sum((x_vals[i] - mx) ** 2 for i in range(window))
        slope = num / den if den != 0 else 0.0
        
        base_pred = prices[-1] + slope * self.horizon_days
        
        # Bounded dynamic residual correction
        recent_high = max(prices[-20:])
        recent_low = min(prices[-20:])
        envelope_range = recent_high - recent_low
        
        # Adaptive sign and volatility scaling
        sign_persistence = 1.0 if recent_trend >= 0 else -1.0
        adjustment = sign_persistence * recent_vol * prices[-1] * 0.35 * (self.horizon_days ** 0.5)
        
        # Clamp adjustment to avoid excessive drift
        max_allowable_shift = 0.5 * envelope_range
        if adjustment > max_allowable_shift:
            adjustment = max_allowable_shift
        elif adjustment < -max_allowable_shift:
            adjustment = -max_allowable_shift
            
        final_pred = base_pred + adjustment
        
        # Ensure bounds against extreme high/low envelopes
        upper_bound = recent_high + envelope_range
        lower_bound = max(1.0, recent_low - envelope_range)
        if final_pred > upper_bound:
            final_pred = upper_bound
        if final_pred < lower_bound:
            final_pred = lower_bound
            
        return float(final_pred)

def predict(case):
    dates = case['dates']
    prices = case['prices']
    horizon = case['horizon']
    model = Model(horizon)
    return model.fit_predict(dates, prices)
