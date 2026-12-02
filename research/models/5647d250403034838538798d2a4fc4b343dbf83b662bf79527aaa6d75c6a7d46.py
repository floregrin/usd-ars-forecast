import math

def parse_date(d_str):
    parts = d_str.split('-')
    return int(parts[0]), int(parts[1]), int(parts[2])

def date_to_days(y, m, d):
    return y * 365 + m * 30 + d

def predict(case):
    dates = case["dates"]
    prices = case["prices"]
    horizon = case["horizon"]
    
    if not prices:
        return 1.0
    
    last_price = prices[-1]
    n = len(prices)
    
    # Calculate short and medium term returns for momentum/trend detection
    w_short = min(10, n)
    w_med = min(60, n)
    w_long = min(252, n)
    
    ret_short = (last_price / prices[-w_short]) - 1.0 if w_short > 1 else 0.0
    ret_med = (last_price / prices[-w_med]) - 1.0 if w_med > 1 else 0.0
    ret_long = (last_price / prices[-w_long]) - 1.0 if w_long > 1 else 0.0
    
    # Realized volatility over medium term
    if n > 1:
        rets = []
        for i in range(1, n):
            r = math.log(prices[i] / prices[i-1])
            rets.append(r)
        subset = rets[-w_med:]
        mean_r = sum(subset) / len(subset)
        var_r = sum((x - mean_r)**2 for x in subset) / max(1, len(subset) - 1)
        vol = math.sqrt(var_r) * math.sqrt(252)
    else:
        vol = 0.1
        
    # Trend persistence blending: combine short, med, long with damping
    # Incumbent was robust, we keep a mild drift but bound it tightly against extreme volatility
    trend_signal = 0.5 * ret_med + 0.3 * ret_short + 0.2 * ret_long
    
    # Dampen trend if volatility is extremely high (tail event protection)
    damping = 1.0 / (1.0 + max(0.0, vol - 0.15))
    
    if horizon == "3M":
        # Horizon approx 63 trading days/ 3 months
        horizon_days = 63
        drift = trend_signal * 0.4 * damping
        expected_return = drift * (horizon_days / 252.0)
        # Add a very light mean reversion pull towards median of recent window
        recent_prices = prices[-w_med:]
        med_price = sorted(recent_prices)[len(recent_prices)//2]
        mr_pull = 0.1 * (med_price / last_price - 1.0)
        final_return = expected_return + mr_pull
        return max(0.01, last_price * (1.0 + final_return))
        
    elif horizon == "6M":
        # Horizon approx 126 trading days/ 6 months
        horizon_days = 126
        drift = trend_signal * 0.25 * damping
        expected_return = drift * (horizon_days / 252.0)
        recent_prices = prices[-w_long:]
        med_price = sorted(recent_prices)[len(recent_prices)//2]
        mr_pull = 0.15 * (med_price / last_price - 1.0)
        final_return = expected_return + mr_pull
        return max(0.01, last_price * (1.0 + final_return))
        
    return last_price
