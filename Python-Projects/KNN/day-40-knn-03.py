import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

students = {
    "CGPA":[6.2,6.8,7.0,7.5,8.0,8.3,8.7,9.0,9.2,9.5],
    "Projects":[1,2,2,3,3,4,4,5,5,6],
    "Internships":[0,0,1,1,1,2,2,2,3,3],
    "Placed":[0,0,0,1,1,1,1,1,1,1]
}

df = pd.DataFrame(students)

print(df)

X = df[
    [
        "CGPA",
        "Projects",
        "Internships"
    ]
]

y = df["Placed"]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

params = {
    "n_neighbors": [3, 5, 7, 9, 11],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"]
}

grid = GridSearchCV(
    KNeighborsClassifier(),
    params,
    cv=5
)

grid.fit(X_train, y_train)

print("Best Parameters:")
print(grid.best_params_)

print("Best CV Score:")
print(grid.best_score_)