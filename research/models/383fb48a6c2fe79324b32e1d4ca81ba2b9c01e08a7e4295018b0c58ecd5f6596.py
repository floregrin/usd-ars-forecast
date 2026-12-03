import math

def parse_date(d_str):
    parts = d_str.split('T')[0].split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_ordinal(y, m, d):
    return y * 365 + m * 30 + d

def get_feature_matrix(prices):
    n = len(prices)
    features = []
    for i in range(n):
        p = prices[i]
        # Simple lags and returns
        r1 = (p - prices[max(0, i-1)]) / prices[max(0, i-1)]
        r7 = (p - prices[max(0, i-7)]) / prices[max(0, i-7)]
        r30 = (p - prices[max(0, i-30)]) / prices[max(0, i-30)]
        
        # Volatility proxies
        window = prices[max(0, i-30):i+1]
        mean_w = sum(window) / len(window)
        var_w = sum((x - mean_w)**2 for x in window) / max(1, len(window)-1)
        vol = math.sqrt(var_w) / (mean_w + 1e-8)
        
        # Linear slope over recent period
        sub = prices[max(0, i-60):i+1]
        n_sub = len(sub)
        if n_sub > 1:
            x_mean = (n_sub - 1) / 2.0
            y_mean = sum(sub) / n_sub
            num = sum((k - x_mean) * (sub[k] - y_mean) for k in range(n_sub))
            den = sum((k - x_mean)**2 for k in range(n_sub))
            slope = num / (den + 1e-8)
        else:
            slope = 0.0
            
        features.append([r1, r7, r30, vol, slope, p])
    return features

def predict(case):
    dates = case['dates']
    prices = case['prices']
    horizon = case['horizon']
    
    current_price = prices[-1]
    features = get_feature_matrix(prices)
    
    # Horizon offset mapping
    horizon_days = 90 if horizon == '3M' else 180
    
    # Extract recent trend and volatility features from the latest point
    latest = features[-1]
    r1, r7, r30, vol, slope, p = latest
    
    # Compute a regularized drift projection blended with exponential smoothing
    # Ridge-like shrinkage applied to slope
    shrinkage_factor = 0.45
    dampened_slope = slope * shrinkage_factor
    
    # Volatility adjustment to prevent extreme extrapolation
    vol_cap = max(0.005, min(vol, 0.05))
    trend_component = dampened_slope * horizon_days
    
    # Mean reversion component based on 30-day deviation
    mean_30 = sum(prices[-min(30, len(prices)):]) / min(30, len(prices))
    reversion_component = (mean_30 - current_price) * 0.1
    
    # Combine components with robust weights
    predicted_price = current_price + trend_component * (1.0 - vol_cap * 5) + reversion_component
    
    # Ensure prediction is strictly positive and bounded rationally
    if predicted_price <= 0:
        predicted_price = current_price * 0.99
        
    # Safety cap against extreme divergence from historical volatility
    max_move = current_price * vol_cap * math.sqrt(horizon_days)
    lower_bound = current_price - max_move * 2.0
    upper_bound = current_price + max_move * 2.0
    
    if predicted_price < lower_bound:
        predicted_price = lower_bound
    elif predicted_price > upper_bound:
        predicted_price = upper_bound
        
    return float(predicted_price)
