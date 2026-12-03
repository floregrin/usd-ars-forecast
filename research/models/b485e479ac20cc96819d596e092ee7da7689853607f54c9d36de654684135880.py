import math

def parse_date(date_str):
    parts = date_str.split('T')[0].split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_days(y, m, d):
    return y * 365 + m * 30 + d

def predict(case):
    dates = case['dates']
    prices = case['prices']
    horizon = case['horizon']
    
    if not prices:
        return 1.0
    
    current_price = prices[-1]
    n = len(prices)
    
    if n < 10:
        return current_price
    
    # Compute log returns
    log_returns = []
    for i in range(1, n):
        if prices[i-1] > 0 and prices[i] > 0:
            log_returns.append(math.log(prices[i] / prices[i-1]))
        else:
            log_returns.append(0.0)
            
    if not log_returns:
        return current_price
        
    # Determine horizon length in days
    if horizon == '3M':
        horizon_days = 63
        drift_weight = 0.5
    elif horizon == '6M':
        horizon_days = 126
        drift_weight = 0.65
    else:
        horizon_days = 21
        drift_weight = 0.2
        
    # Recent vs long-term drift estimation
    recent_window = min(30, len(log_returns))
    recent_returns = log_returns[-recent_window:]
    mean_recent_ret = sum(recent_returns) / len(recent_returns)
    
    long_window = min(252, len(log_returns))
    long_returns = log_returns[-long_window:]
    mean_long_ret = sum(long_returns) / len(long_returns)
    
    # Blended daily drift with momentum damping
    blended_daily_drift = (0.7 * mean_long_ret) + (0.3 * mean_recent_ret)
    
    # Volatility estimation for scaling
    mean_ret = sum(log_returns) / len(log_returns)
    variance = sum((r - mean_ret) ** 2 for r in log_returns) / len(log_returns)
    daily_vol = math.sqrt(max(variance, 1e-8))
    
    # Volatility expansion factor over the horizon (square root of time with mean-reversion dampener)
    time_scaling = math.sqrt(horizon_days)
    
    # Expected total log return
    expected_log_return = (blended_daily_drift * horizon_days * drift_weight)
    
    # Guard against extreme tail projections
    max_allowed_move = 3.0 * daily_vol * time_scaling
    if expected_log_return > max_allowed_move:
        expected_log_return = max_allowed_move
    elif expected_log_return < -max_allowed_move:
        expected_log_return = -max_allowed_move
        
    predicted_price = current_price * math.exp(expected_log_return)
    
    return max(0.01, predicted_price)
