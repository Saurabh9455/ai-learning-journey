from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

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

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

model = KNeighborsClassifier(
    n_neighbors=5
)

model.fit(
    X_train_scaled,
    y_train
)

prediction = model.predict(
    X_test_scaled
)

accuracy = accuracy_score(
    y_test,
    prediction
)

print(accuracy)