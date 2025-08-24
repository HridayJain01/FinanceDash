import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Generate synthetic revenue data (for demonstration)
dates = pd.date_range(start="2022-01-01", periods=100, freq="M")
np.random.seed(42)
revenue = np.cumsum(np.random.normal(loc=10000, scale=2000, size=len(dates)))
data = pd.DataFrame({"date": dates, "revenue": revenue})
data["month"] = data["date"].dt.month

data["revenue_lag1"] = data["revenue"].shift(1)
data = data.dropna()

# Features and target
X = data[["month", "revenue_lag1"]]
y = data["revenue"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Random Forest Regression
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Test RMSE: {rmse:.2f}")

# Forecast next 6 months
def forecast_next_months(model, last_row, months=6):
    forecasts = []
    last_revenue = last_row["revenue"]
    last_month = last_row["month"]
    for i in range(months):
        next_month = (last_month % 12) + 1
        X_new = np.array([[next_month, last_revenue]])
        pred = model.predict(X_new)[0]
        forecasts.append(pred)
        last_revenue = pred
        last_month = next_month
    return forecasts

last_row = data.iloc[-1]
future_forecast = forecast_next_months(rf, last_row, months=6)
print("Next 6 months revenue forecast:", future_forecast)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(data["date"], data["revenue"], label="Actual Revenue")
plt.plot(data["date"].iloc[-len(y_test):], y_pred, label="Predicted Revenue", linestyle="--")
future_dates = pd.date_range(start=data["date"].iloc[-1] + pd.offsets.MonthBegin(), periods=6, freq="M")
plt.plot(future_dates, future_forecast, label="Forecast", marker="o")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.title("Revenue Forecasting with Random Forest")
plt.legend()
plt.tight_layout()
plt.show()
