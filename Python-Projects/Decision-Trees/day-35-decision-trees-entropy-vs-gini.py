import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt_gini
import matplotlib.pyplot as plt_entropy

students = {
    "StudyHours":[2,3,4,5,6,7,8,9,10,11],
    "Attendance":[60,65,70,75,80,82,85,88,92,95],
    "Assignments":[2,3,4,5,6,7,8,9,10,10],
    "Pass":[0,0,0,1,1,1,1,1,1,1]
}

df = pd.DataFrame(students)

print(df)

X = df[["StudyHours", "Attendance", "Assignments"]]

y = df["Pass"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

model_gini = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

model_entropy = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)

model_gini.fit(
    X_train,
    y_train
)

model_entropy.fit(
    X_train,
    y_train
)

prediction_gini = model_gini.predict(
    [[6,82,7]]
)


prediction_entropy = model_entropy.predict(
    [[6,82,7]]
)


print(prediction_gini)
print(prediction_entropy)

plt_gini.figure(figsize=(10,6))
plt_entropy.figure(figsize=(10,6))

plot_tree(
    model_gini,
    feature_names=["StudyHours", "Attendance", "Assignments"],
    class_names=["Fail", "Pass"],
    filled=True
)

plt_gini.show()

plot_tree(
    model_entropy,
    feature_names=["StudyHours", "Attendance", "Assignments"],
    class_names=["Fail", "Pass"],
    filled=True
)

plt_entropy.show()