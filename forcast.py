"""
Predictive model to forecast future trends.

Models compared (time-based holdout, no shuffling):
    1. Seasonal Naive          - baseline to beat
    2. Holt-Winters (ETS)      - classic time-series model (trend + seasonality)
    3. Gradient Boosting       - regression on lag / rolling / calendar features

Usage:
    python forecast_trends.py                                  # synthetic demo data
    python forecast_trends.py data.csv date_col value_col      # your own data
        e.g. python forecast_trends.py sales.csv order_date revenue

The CSV just needs a date column and a numeric value column. Data is resampled
to monthly; change FREQ / SEASON_LEN below for daily ("D", 7) or weekly ("W", 52).
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # remove for interactive windows
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

FREQ = "MS"          # month start; "D" daily, "W" weekly
SEASON_LEN = 12      # seasonal period: 12 for monthly, 7 for daily, 52 for weekly
TEST_SIZE = 12       # periods held out for evaluation
HORIZON = 12         # periods to forecast into the future
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def make_synthetic_data(n_months=96):
    rng = np.random.default_rng(RANDOM_STATE)
    idx = pd.date_range("2018-01-01", periods=n_months, freq="MS")
    t = np.arange(n_months)
    trend = 1000 + 12 * t
    seasonal = 180 * np.sin(2 * np.pi * (t % 12) / 12 - 1.0)
    noise = rng.normal(0, 45, n_months)
    y = trend + seasonal + noise
    # sprinkle in dirt: missing values and an outlier
    y[[10, 40]] = np.nan
    y[60] = y[60] * 3
    return pd.Series(y, index=idx, name="value")


def load_data():
    if len(sys.argv) >= 4:
        df = pd.read_csv(sys.argv[1], parse_dates=[sys.argv[2]])
        s = df.set_index(sys.argv[2])[sys.argv[3]].astype(float)
        s.name = "value"
        return s
    print("No CSV supplied -> using synthetic demo data.\n")
    return make_synthetic_data()


# ---------------------------------------------------------------------------
# 2. Clean + preprocess
# ---------------------------------------------------------------------------
def clean_series(s):
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="first")]
    s = s.resample(FREQ).sum(min_count=1)        # regular frequency, gaps become NaN

    n_missing = s.isna().sum()

    # Outliers: flag points far from a rolling median (robust z-score), then null them
    med = s.rolling(SEASON_LEN, center=True, min_periods=3).median()
    resid = s - med
    mad = np.nanmedian(np.abs(resid - np.nanmedian(resid)))
    robust_z = 0.6745 * resid / mad
    outliers = robust_z.abs() > 5
    s_clean = s.mask(outliers)

    s_clean = s_clean.interpolate(method="time").bfill().ffill()
    print(f"Cleaning: {n_missing} missing values, {int(outliers.sum())} outliers "
          f"-> interpolated.")
    return s_clean, outliers


# ---------------------------------------------------------------------------
# 3. Feature engineering for the regression model
# ---------------------------------------------------------------------------
LAGS = [1, 2, 3, 6, 12]


def build_features(y, with_target=True):
    """Features use only past values, so they are safe for forecasting."""
    df = pd.DataFrame({"y": y})
    for lag in LAGS:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df["roll_mean_3"] = df["y"].shift(1).rolling(3).mean()
    df["roll_mean_12"] = df["y"].shift(1).rolling(12).mean()
    df["roll_std_12"] = df["y"].shift(1).rolling(12).std()
    df["month"] = df.index.month
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    df["t"] = np.arange(len(df))
    return df


def ml_forecast(train, steps):
    """Fit on train, then forecast `steps` ahead recursively (feeding predictions back in)."""
    feat = build_features(train).dropna()
    X, y = feat.drop(columns="y"), feat["y"]
    # Predict the *change from lag_12* so the model extrapolates trend instead of
    # being capped at the max value seen in training (a known tree-model limitation).
    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
        random_state=RANDOM_STATE
    ).fit(X, y - X["lag_12"])

    history = train.copy()
    preds = []
    future_idx = pd.date_range(train.index[-1], periods=steps + 1, freq=FREQ)[1:]
    for ts in future_idx:
        history.loc[ts] = np.nan
        row = build_features(history).loc[[ts]].drop(columns="y")
        yhat = model.predict(row)[0] + row["lag_12"].iloc[0]
        history.loc[ts] = yhat
        preds.append(yhat)
    return pd.Series(preds, index=future_idx), model, X.columns


def hw_forecast(train, steps):
    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=SEASON_LEN,
        initialization_method="estimated"
    ).fit()
    return model.forecast(steps)


def seasonal_naive(train, steps):
    vals = train.iloc[-SEASON_LEN:].values
    idx = pd.date_range(train.index[-1], periods=steps + 1, freq=FREQ)[1:]
    return pd.Series(np.resize(vals, steps), index=idx)


# ---------------------------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------------------------
def metrics(actual, pred):
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = np.mean(np.abs((actual - pred) / actual)) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape}


def evaluate(series):
    train, test = series.iloc[:-TEST_SIZE], series.iloc[-TEST_SIZE:]

    preds = {
        "Seasonal Naive": seasonal_naive(train, TEST_SIZE),
        "Holt-Winters": hw_forecast(train, TEST_SIZE),
    }
    preds["Gradient Boosting"], _, _ = ml_forecast(train, TEST_SIZE)

    results = pd.DataFrame({name: metrics(test.values, p.values)
                            for name, p in preds.items()}).T.round(2)
    results = results.sort_values("RMSE")
    print("\n=== Holdout accuracy (last %d periods) ===" % TEST_SIZE)
    print(results.to_string())
    return train, test, preds, results


# ---------------------------------------------------------------------------
# 5. Visualize
# ---------------------------------------------------------------------------
def plot_decomposition(series):
    from statsmodels.tsa.seasonal import seasonal_decompose
    dec = seasonal_decompose(series, model="additive", period=SEASON_LEN)
    fig = dec.plot()
    fig.set_size_inches(10, 7)
    plt.tight_layout()
    plt.savefig("01_decomposition.png", dpi=150)
    plt.close()


def plot_holdout(train, test, preds):
    plt.figure(figsize=(11, 5))
    plt.plot(train.index[-36:], train.iloc[-36:], label="Train", color="gray")
    plt.plot(test.index, test, label="Actual", color="black", linewidth=2)
    for name, p in preds.items():
        plt.plot(p.index, p, linestyle="--", marker="o", markersize=3, label=name)
    plt.title("Model Comparison on Holdout Period")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("02_holdout_comparison.png", dpi=150)
    plt.close()


def plot_future(series, best_name):
    if best_name == "Gradient Boosting":
        fc, _, _ = ml_forecast(series, HORIZON)
    elif best_name == "Holt-Winters":
        fc = hw_forecast(series, HORIZON)
    else:
        fc = seasonal_naive(series, HORIZON)

    # Rough 95% band from the best model's holdout residual spread
    train, test = series.iloc[:-TEST_SIZE], series.iloc[-TEST_SIZE:]
    holdout_fc = {"Gradient Boosting": lambda: ml_forecast(train, TEST_SIZE)[0],
                  "Holt-Winters": lambda: hw_forecast(train, TEST_SIZE),
                  "Seasonal Naive": lambda: seasonal_naive(train, TEST_SIZE)}[best_name]()
    sigma = np.std(test.values - holdout_fc.values)
    lower, upper = fc - 1.96 * sigma, fc + 1.96 * sigma

    plt.figure(figsize=(11, 5))
    plt.plot(series.index, series, label="History", color="black")
    plt.plot(fc.index, fc, label=f"Forecast ({best_name})", color="tab:red", linewidth=2)
    plt.fill_between(fc.index, lower, upper, color="tab:red", alpha=0.2, label="~95% interval")
    plt.title(f"{HORIZON}-Period Forecast")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("03_future_forecast.png", dpi=150)
    plt.close()

    out = pd.DataFrame({"forecast": fc.round(2), "lower_95": lower.round(2),
                        "upper_95": upper.round(2)})
    out.to_csv("forecast_output.csv")
    return out


def plot_residuals_and_importance(test, preds, train):
    best_pred = preds["Gradient Boosting"]
    resid = test.values - best_pred.values
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(test.index, resid, width=20)
    ax[0].axhline(0, color="black", linewidth=0.8)
    ax[0].set(title="Gradient Boosting Residuals (Actual - Predicted)")
    _, model, cols = ml_forecast(train, 1)
    imp = pd.Series(model.feature_importances_, index=cols).sort_values().tail(10)
    imp.plot(kind="barh", ax=ax[1], title="Top Feature Importances")
    plt.tight_layout()
    plt.savefig("04_residuals_importance.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
def main():
    raw = load_data()
    series, outliers = clean_series(raw)
    print(f"Series: {series.index[0].date()} -> {series.index[-1].date()} "
          f"({len(series)} periods)")

    plot_decomposition(series)
    train, test, preds, results = evaluate(series)
    plot_holdout(train, test, preds)
    plot_residuals_and_importance(test, preds, train)

    best = results.index[0]
    print(f"\nBest model by RMSE: {best}")
    out = plot_future(series, best)
    print(f"\n=== {HORIZON}-period forecast ===")
    print(out.to_string())
    print("\nSaved: forecast_output.csv and 4 PNG charts.")


if __name__ == "__main__":
    main()