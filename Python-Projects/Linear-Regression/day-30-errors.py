import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

data = {
    "StudyHours":[1,2,3,4,5],
    "Marks":[35,45,58,70,82]
}

df = pd.DataFrame(data)

X = df[["StudyHours"]]

y = df["Marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("MAE:",
      mean_absolute_error(y_test,predictions))

mse = mean_squared_error(
    y_test,
    predictions
)

print("MSE:",mse)

print("RMSE:",np.sqrt(mse))

print("R2:",
      r2_score(y_test,predictions))