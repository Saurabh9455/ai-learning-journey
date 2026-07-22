import pandas as pd

from sklearn.linear_model import LinearRegression

data = {
    "StudyHours": [1,2,3,4,5],
    "Marks": [35,45,58,70,82]
}

df = pd.DataFrame(data)

X = df[["StudyHours"]]

y = df["Marks"]

model = LinearRegression()

model.fit(X, y)

print("Slope:", model.coef_)

print("Intercept:", model.intercept_)

prediction = model.predict([[6]])

print("Predicted Marks:", prediction)