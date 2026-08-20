import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

employees = {
    "Experience":[1,2,3,5,7,8,10,12,15,18,20,22],
    "Performance":[60,65,70,80,85,88,92,96,98,99,99,100],
    "TrainingHours":[10,15,20,30,35,40,50,60,70,80,90,100],
    "Leadership":[45,50,55,65,72,78,84,90,94,96,97,99],
    "Promoted":[0,0,0,1,1,1,1,1,1,1,1,1]
}

df = pd.DataFrame(employees)

X = df[["Experience", "Performance", "TrainingHours", "Leadership"]]

y = df["Promoted"]

scores = cross_val_score(
    RandomForestClassifier(random_state=42),
    X,
    y,
    cv=5
)

print(scores)

print(scores.mean())

print(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    oob_score=True,
    random_state=42
)

model.fit(X_train, y_train)

print("OOB Score:", model.oob_score_)

print("Feature Importance:")
print(model.feature_importances_)