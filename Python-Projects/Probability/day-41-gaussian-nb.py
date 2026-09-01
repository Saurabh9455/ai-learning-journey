import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

data = {
    "StudyHours":[1,2,3,4,5,6,7,8,9,10],
    "Attendance":[55,60,65,68,72,78,82,88,92,95],
    "Pass":[0,0,0,0,1,1,1,1,1,1]
}

df = pd.DataFrame(data)

X = df[
    ["StudyHours", "Attendance"]
]

y = df["Pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = GaussianNB()

model.fit(
    X_train,
    y_train
)

predictions = model.predict(
    X_test
)

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        predictions
    )
)