import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor

# ======================
# METRICS
# ======================

def profit_factor(equity_curve):
    gains, losses = [], []

    for i in range(1, len(equity_curve)):
        diff = equity_curve[i] - equity_curve[i-1]
        if diff > 0:
            gains.append(diff)
        else:
            losses.append(abs(diff))

    return sum(gains) / sum(losses) if sum(losses) != 0 else np.inf


def trade_stats(signal_col):
    wins, losses = 0, 0

    for i in range(len(df)):
        if df[signal_col].iloc[i] != 1:
            continue

        entry = df["close"].iloc[i]
        target = entry * 1.02
        stop = entry * 0.995

        for j in range(1, 20):
            if i + j >= len(df):
                break

            price = df["close"].iloc[i + j]

            if price >= target:
                wins += 1
                break
            elif price <= stop:
                losses += 1
                break

    total = wins + losses
    return wins / total if total > 0 else 0


# ======================
# LOAD DATA
# ======================

df = pd.read_csv("SOL_USD_1min.csv")
df["start"] = pd.to_datetime(df["start"])

df = df.set_index("start").resample('15min').last().dropna().reset_index()

# ======================
# INDICATORS
# ======================

delta = df['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss

df['RSI'] = 100 - (100 / (1 + rs))
df['EMA_200'] = df['close'].ewm(span=200, adjust=False).mean()
df['prev_24h_high'] = df['close'].rolling(96).max().shift(1)

# ======================
# NEW FEATURES (CORRECT PLACE)
# ======================

df["volatility"] = df["close"].rolling(20).std()
df["trend"] = df["close"] - df["close"].rolling(50).mean()
df["return_5"] = df["close"].pct_change(5)
df["range"] = df["high"] - df["low"]
df["momentum_10"] = df["close"] / df["close"].shift(10)

# === REAL SIGNAL FEATURES ===

# Trend strength
df["ema_slope"] = df["EMA_200"].diff()

# Distance from key level
df["distance_from_high"] = df["close"] / df["prev_24h_high"]

# Volatility regime (normalized)
#df["volatility_norm"] = df["volatility"] / df["close"]

# Momentum acceleration
df["momentum_change"] = df["momentum_10"].diff()

# Short-term structure
#df["higher_high"] = (df["high"] > df["high"].shift(1)).astype(int)
#df["lower_low"] = (df["low"] < df["low"].shift(1)).astype(int)
# === NORMALIZED / RELATIVE FEATURES ===

df["rsi_z"] = (df["RSI"] - df["RSI"].rolling(50).mean()) / df["RSI"].rolling(50).std()

df["volatility_z"] = (df["volatility"] - df["volatility"].rolling(50).mean()) / df["volatility"].rolling(50).std()

df["trend_strength"] = df["trend"] / df["close"]

df["range_pct"] = df["range"] / df["close"]

df["forward_return_5"] = df["close"].shift(-5) / df["close"] - 1
df["hour"] = df["start"].dt.hour
df["above_ema"] = (df["close"] > df["EMA_200"]).astype(int)

df["forward_return_10"] = df["close"].shift(-10) / df["close"] - 1

df["volatility_regime"] = (df["volatility_z"] > 0).astype(int)

# ======================
# SIGNAL
# ======================

df["signal"] = (df["RSI"] < 45).astype(int)
# Updated Signal Logic
# ======================

#df["signal"] = ((df["RSI"] < 35) & (df["volatility_z"] < 0)).astype(int)
'''

df["signal"] = (
    (df["RSI"] < 40) &
    (df["close"] > df["EMA_200"])
).astype(int)

df["signal"] = (
    (df["RSI"] < 40) &
    (df["volatility_z"] < 1)
).astype(int)

df["signal"] = (
    (df["RSI"] < 35) &
    (df["volatility_z"] < 0.5)
).astype(int)
'''


#df["signal"] = (df["RSI"] < 40).astype(int)
# ======================
# LABEL CREATION
# ======================

outcomes = []

for i in range(len(df)):
    if df["signal"].iloc[i] == 1:
        entry = df["close"].iloc[i]
        target = entry * 1.01
        stop = entry * 0.995

        result = 0

        for j in range(1, 20):
            if i + j >= len(df):
                break

            price = df["close"].iloc[i + j]

            if price >= target:
                result = 1
                break
            elif price <= stop:
                result = 0
                break

        outcomes.append((i, result))



# ======================
# DATASET
# ======================

rows = []
indices = []

for idx, outcome in outcomes:
    row = df.iloc[idx]

    rows.append({
        "rsi": row["RSI"],
        "ema_diff": row["close"] - row["EMA_200"],
        "volatility": row["volatility"],
        "trend": row["trend"],
        "return_5": row["return_5"],
        "range": row["range"],
        "momentum_10": row["momentum_10"],
        
        # NEW FEATURES
        "ema_slope": row["ema_slope"],
        "distance_from_high": row["distance_from_high"],
        # "volatility_norm": row["volatility_norm"],  # Commented out in DF
        "momentum_change": row["momentum_change"],
        # "higher_high": row["higher_high"],          # Commented out in DF
        # "lower_low": row["lower_low"],              # Commented out in DF

        "rsi_z": row["rsi_z"],                      # Commented out in DF
        "volatility_z": row["volatility_z"],
        "trend_strength": row["trend_strength"],
        # "range_pct": row["range_pct"],              # Commented out in DF
        "forward_return_10": row["forward_return_10"],

        "outcome": outcome
    })


    indices.append(idx)

dataset = pd.DataFrame(rows)
dataset.index = indices   # 🔥 THIS FIXES ALIGNMENT
dataset = dataset.dropna()

# ======================
# WALK-FORWARD ML
# ======================

window = 300
step = 50

dataset = dataset.reset_index(drop=True)
df = df.reset_index(drop=True)

df["ml_score_wf"] = np.nan

for start in range(0, len(dataset) - window - step, step):

    train = dataset.iloc[start:start+window]
    test  = dataset.iloc[start+window:start+window+step]

    X_train = train.drop(columns=["outcome", "forward_return_10"])
    #y_train = train["forward_return_10"]
    y_train = train["outcome"]

    #model = RandomForestClassifier(...)
    
  #  model = RandomForestRegressor(
   #     n_estimators=150,
    #    max_depth=6,
   #     random_state=42
 ##   )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        #class_weight="balanced",
        min_samples_leaf=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    X_test = test.drop(columns=["outcome", "forward_return_10"])

    preds = model.predict_proba(X_test)[:, 1]
    #preds = model.predict(X_test)
    df.loc[test.index, "ml_score_wf"] = preds

# ======================
# FILTER
# ======================

df = df.dropna(subset=["ml_score_wf"])

threshold = df["ml_score_wf"].quantile(0.85)
#threshold = 0.55

df["filtered_signal"] = (
    (df["signal"] == 1) &
    (df["ml_score_wf"] > threshold) #&
    #(df["volatility_z"] > 0) &
    #(df["trend_strength"] < 0)
).astype(int)

print("\nOriginal trades:", df["signal"].sum())
print("Filtered trades:", df["filtered_signal"].sum())

# ======================
# BACKTEST
# ======================

def run_backtest(signal_col, fee=0.001, risk_per_trade=0.01):
    balance = 1000.0
    equity_curve = []

    for i in range(len(df)):
        if df[signal_col].iloc[i] != 1:
            equity_curve.append(balance)
            continue

        entry = df["close"].iloc[i]
        risk = balance * risk_per_trade

        stop = entry * 0.995
        target = entry * 1.01

        size = risk / (entry - stop)
        size = min(size, balance / entry)

        balance -= size * entry * (1 + fee)

        for j in range(1, 40):
            if i + j >= len(df):
                break

            price = df["close"].iloc[i + j]

            if price >= target:
                exit_price = target
                break
            elif price <= stop:
                exit_price = stop
                break
        else:
            exit_price = df["close"].iloc[min(i+19, len(df)-1)]

        balance += size * exit_price * (1 - fee)
        equity_curve.append(balance)

    return balance, equity_curve

def max_drawdown(curve):
    if len(curve) == 0:
        return 0

    peak = curve[0]
    max_dd = 0

    for val in curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak
        max_dd = max(max_dd, dd)

    return max_dd


def sharpe_ratio(curve):
    if len(curve) < 2:
        return 0

    returns = np.diff(curve) / np.array(curve[:-1])
    return np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) != 0 else 0


# ======================
# RESULTS
# ======================

base_balance, base_curve = run_backtest("signal")
ml_balance, ml_curve = run_backtest("filtered_signal")

print(f"\nProfit Factor Base: {profit_factor(base_curve):.2f}")
print(f"Profit Factor ML:   {profit_factor(ml_curve):.2f}")

print("\nML score by outcome:")
print(dataset.groupby("outcome").mean())
print(df.groupby("filtered_signal")["ml_score_wf"].mean())

print("\nML score distribution:")
print(df["ml_score_wf"].value_counts().head(10))

print(f"\nWin Rate Base: {trade_stats('signal'):.2%}")
print(f"Win Rate ML:   {trade_stats('filtered_signal'):.2%}")

print("\nAverage ML score for winners vs losers:")
print(dataset.groupby("outcome")["rsi_z"].mean())

print(df["ml_score_wf"].describe())
thresholds = [0.0, 0.001, 0.002, 0.003, 0.005]

print(model.feature_importances_)

print("RSI < 35:", (df["RSI"] < 35).sum())
print("vol_z < 0:", (df["volatility_z"] < 0).sum())
print("BOTH:", df["signal"].sum())

print("\n--- PERFORMANCE ---")
print(f"Base: ${base_balance:.2f}")
print(f"ML:   ${ml_balance:.2f}")

print(f"\nDrawdown Base: {max_drawdown(base_curve):.2%}")
print(f"Drawdown ML:   {max_drawdown(ml_curve):.2%}")


print(f"\nSharpe Base: {sharpe_ratio(base_curve):.2f}")
print(f"Sharpe ML:   {sharpe_ratio(ml_curve):.2f}")



for t in thresholds:
    trades = ((df["signal"] == 1) & (df["ml_score_wf"] > t)).sum()
    print(t, trades)
