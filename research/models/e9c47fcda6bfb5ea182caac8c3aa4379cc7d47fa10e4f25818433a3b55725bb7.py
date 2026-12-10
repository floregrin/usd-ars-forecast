import math
from datetime import datetime, timedelta

def parse_date(d_str):
    return datetime.strptime(d_str[:10], "%Y-%m-%d")

def predict(case):
    dates = [parse_date(d) for d in case["dates"]]
    prices = [float(p) for p in case["prices"]]
    horizon_str = case["horizon"]
    
    if not dates or not prices:
        return 100.0
    
    # Determine horizon trading days
    if horizon_str == "6M":
        horizon_days = 126
    elif horizon_str == "1Y":
        horizon_days = 252
    else:
        horizon_days = 63
        
    last_price = prices[-1]
    
    # Calculate historical drift over available window (up to 180 days)
    lookback = min(180, len(prices))
    if lookback > 1:
        start_price = prices[-lookback]
        total_return = (last_price / start_price) - 1.0
        daily_drift = total_return / lookback
    else:
        daily_drift = 0.0
        
    # Apply a damping factor to drift to prevent explosive extrapolation over 6M/1Y
    damped_drift = daily_drift * 0.35
    
    # Mean-reverting error correction term: trailing 30-day residual adjustment
    res_window = min(30, len(prices))
    if res_window > 1:
        recent_prices = prices[-res_window:]
        # Simple linear trend inside the window
        mean_p = sum(recent_prices) / res_window
        residual_correction = (last_price - mean_p) * 0.15
    else:
        residual_correction = 0.0
        
    # Compute forecast
    projected_return = damped_drift * horizon_days
    raw_forecast = last_price * (1.0 + projected_return) - residual_correction
    
    # Enforce strict positivity
    return max(1.0, float(raw_forecast))