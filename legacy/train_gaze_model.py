
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

data = pd.read_csv("calibration_data.csv")

features = [
    "iris1_x",
    "iris1_y",
    "iris2_x",
    "iris2_y"
]

X = data[features]
y = data[["target_x", "target_y"]]
groups = data["target_id"]

split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.33,
    random_state=42
)

train_idx, test_idx = next(
    split.split(X, y, groups)
)

model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

model.fit(
    X.iloc[train_idx],
    y.iloc[train_idx]
)

predictions = model.predict(X.iloc[test_idx])
actual = y.iloc[test_idx].to_numpy()

mae_x = mean_absolute_error(actual[:, 0], predictions[:, 0])
mae_y = mean_absolute_error(actual[:, 1], predictions[:, 1])

errors = np.sqrt(
    (predictions[:, 0] - actual[:, 0]) ** 2
    + (predictions[:, 1] - actual[:, 1]) ** 2
)

print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))
print("X-coordinate MAE:", round(mae_x, 2), "pixels")
print("Y-coordinate MAE:", round(mae_y, 2), "pixels")
print("Average gaze-point error:", round(errors.mean(), 2), "pixels")

joblib.dump(model, "gaze_model.pkl")

print("Model saved as gaze_model.pkl")
