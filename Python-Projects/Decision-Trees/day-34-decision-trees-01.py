import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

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

model = DecisionTreeClassifier(
    random_state=42
)

model.fit(
    X_train,
    y_train
)

prediction = model.predict(
    [[6,82,7]]
)

print(prediction)
plt.figure(figsize=(10,6))

plot_tree(
    model,
    feature_names=["StudyHours", "Attendance", "Assignments"],
    class_names=["Fail", "Pass"],
    filled=True
)

plt.show()