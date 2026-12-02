import math

def parse_date(d_str):
    parts = d_str.split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_ordinal(y, m, d):
    days = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    total = y * 365 + (y - 1) // 4 - (y - 1) // 100 + (y - 1) // 400
    total += days[m - 1]
    if m > 2 and leap:
        total += 1
    total += d
    return total

def predict(case):
    dates = case['dates']
    prices = case['prices']
    horizon = case['horizon']
    
    n = len(prices)
    if n == 0:
        return 1.0
    
    last_price = prices[-1]
    
    # Compute daily log returns
    log_returns = []
    for i in range(1, n):
        if prices[i-1] > 0 and prices[i] > 0:
            log_returns.append(math.log(prices[i] / prices[i-1]))
        else:
            log_returns.append(0.0)
            
    if not log_returns:
        return last_price
        
    # Horizon mapping in business days
    h_days = 63 if horizon == '3M' else 126
    
    # Rolling window for volatility and drift (last 60 days or all available)
    window = min(60, len(log_returns))
    recent_returns = log_returns[-window:]
    
    mean_ret = sum(recent_returns) / len(recent_returns)
    variance = sum((r - mean_ret) ** 2 for r in recent_returns) / max(1, len(recent_returns) - 1)
    vol = math.sqrt(variance) if variance > 0 else 0.001
    
    # Long-term drift estimation (entire series or up to 252 days)
    long_window = min(252, len(log_returns))
    long_returns = log_returns[-long_window:]
    long_mean_ret = sum(long_returns) / len(long_returns)
    
    # Ornstein-Uhlenbeck mean-reversion parameters
    # Speed of mean reversion
    kappa = 0.05
    # Target level (long term mean price relative or log price)
    # We blend short-term momentum with long-term mean return, dampened by volatility
    blended_drift = 0.3 * mean_ret + 0.7 * long_mean_ret
    
    # Volatility-scaled mean-reverting drift adjustment
    # As horizon increases, mean reversion pulls the expected return towards a stable long-term drift
    expected_log_return = 0.0
    current_price = last_price
    
    for step in range(1, h_days + 1):
        # Mean reversion factor decreases effective drift impact over time
        d_drift = blended_drift * math.exp(-kappa * step)
        expected_log_return += d_drift
        
    # Apply volatility adjustment boundary to prevent explosion
    max_allowed_move = 3.0 * vol * math.sqrt(h_days)
    if expected_log_return > max_allowed_move:
        expected_log_return = max_allowed_move
    elif expected_log_return < -max_allowed_move:
        expected_log_return = -max_allowed_move
        
    predicted_price = last_price * math.exp(expected_log_return)
    
    return float(max(0.0001, predicted_price))
