import math

def parse_iso_date(d_str):
    parts = d_str.split('T')[0].split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_ordinal(y, m, d):
    days_in_months = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0):
        days_in_months[2] = 29
    total_days = d
    for i in range(1, m):
        total_days += days_in_months[i]
    total_days += (y - 1970) * 365 + (y - 1970) // 4 - (y - 1970) // 100 + (y - 1970) // 400
    return total_days

def predict(case):
    dates = case["dates"]
    prices = case["prices"]
    horizon = case["horizon"]
    
    n = len(prices)
    if n == 0:
        return 1.0
    
    current_price = prices[-1]
    
    # Calculate historical returns and volatility
    log_prices = [math.log(p) for p in prices]
    
    # Determine horizon length in trading days approximately
    h_days = 63 if horizon == "3M" else (126 if horizon == "6M" else 21)
    
    if n < 10:
        return current_price
        
    # Compute recent drift and momentum
    # Short-term velocity (last 21 days)
    st_lookback = min(21, n - 1)
    st_return = log_prices[-1] - log_prices[-1 - st_lookback]
    
    # Medium-term velocity (last 63 days)
    mt_lookback = min(63, n - 1)
    mt_return = log_prices[-1] - log_prices[-1 - mt_lookback]
    
    # Long-term velocity (last 126 days)
    lt_lookback = min(126, n - 1)
    lt_return = log_prices[-1] - log_prices[-1 - lt_lookback]
    
    # Volatility estimation (rolling standard deviation of daily log returns)
    log_returns = [log_prices[i] - log_prices[i-1] for i in range(1, n)]
    vol_lookback = min(63, len(log_returns))
    recent_returns = log_returns[-vol_lookback:]
    mean_ret = sum(recent_returns) / len(recent_returns)
    variance = sum((r - mean_ret) ** 2 for r in recent_returns) / max(1, len(recent_returns) - 1)
    daily_vol = math.sqrt(max(1e-8, variance))
    
    # Blend returns for drift estimation
    blended_drift = (0.5 * (st_return / st_lookback) + 
                     0.3 * (mt_return / mt_lookback) + 
                     0.2 * (lt_return / lt_lookback))
                     
    expected_total_drift = blended_drift * h_days
    
    # Mean reversion dampening for longer horizons
    dampening_factor = 0.7 if horizon == "6M" else 0.85
    adjusted_drift = expected_total_drift * dampening_factor
    
    # Volatility cap to prevent extreme forecasts
    max_allowed_move = daily_vol * math.sqrt(h_days) * 2.0
    if adjusted_drift > max_allowed_move:
        adjusted_drift = max_allowed_move
    elif adjusted_drift < -max_allowed_move:
        adjusted_drift = -max_allowed_move
        
    predicted_price = current_price * math.exp(adjusted_drift)
    
    return float(max(1e-5, predicted_price))
