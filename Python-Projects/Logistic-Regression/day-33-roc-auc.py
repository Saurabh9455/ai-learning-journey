import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


loan_data = {
    "Income":[30,35,40,45,50,55,60,70,80,90],
    "CreditScore":[580,600,620,650,680,700,720,740,760,800],
    "Approved":[0,0,0,0,1,1,1,1,1,1]
}
df = pd.DataFrame(loan_data)

X = df[["Income", "CreditScore"]]
y = df["Approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)


model = LogisticRegression()
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities
)

auc = roc_auc_score(
    y_test,
    probabilities
)

print("AUC:", auc)

plt.plot(fpr, tpr)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.show()