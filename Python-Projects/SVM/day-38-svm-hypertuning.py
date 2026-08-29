from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import pandas as pd

customers = {
    "MonthlyCharges":[30,40,50,60,70,80,90,100,110,120],
    "Tenure":[2,4,6,8,12,15,20,24,30,36],
    "SupportCalls":[8,7,6,5,4,3,2,2,1,1],
    "Churn":[1,1,1,1,0,0,0,0,0,0]
}

df = pd.DataFrame(customers)

X = df[["MonthlyCharges", "Tenure", "SupportCalls"]]

y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    random_state=42
)

model.fit(
    X_train,
    y_train
)

prediction = model.predict([82, 14, 4])
print(prediction)
params = {
    "C":[0.1,1,10],
    "gamma":[0.01,0.1,1],
    "kernel":["rbf"]
}

grid = GridSearchCV(
    SVC(),
    params,
    cv=5
)

grid.fit(
    X_train,
    y_train
)

print(grid.best_params_)