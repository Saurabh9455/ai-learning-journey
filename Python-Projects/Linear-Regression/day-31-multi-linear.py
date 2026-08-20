import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

data = {
    "Experience":[1,2,3,5,7],
    "Education":[16,16,17,18,18],
    "Projects":[2,3,5,8,10],
    "Salary":[30000,42000,60000,90000,130000]
}

df = pd.DataFrame(data)

X = df[
    [
        "Experience",
        "Education",
        "Projects"
    ]
]

y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

print("Coefficients:")

print(model.coef_)

print("Intercept:")

print(model.intercept_)

prediction = model.predict(
    [[6,17,9]]
)

print(prediction)