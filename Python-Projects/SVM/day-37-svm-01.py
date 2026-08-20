import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


employees = {
    "Experience":[1,2,3,5,7,8,10,12,15,18],
    "Performance":[60,65,70,80,85,88,92,96,98,99],
    "Leadership":[45,50,55,65,72,78,84,90,94,96],
    "Promoted":[0,0,0,1,1,1,1,1,1,1]
}

df = pd.DataFrame(employees)

X = df[["Experience", "Performance", "Leadership"]]

y = df["Promoted"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = SVC(
    kernel="linear",
    C=1.0,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

prediction = model.predict(
    [[6,80, 70]]
)

print(prediction)