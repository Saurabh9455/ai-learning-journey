import pandas as pd

df = pd.DataFrame({
    "Department": [
        "IT",
        "HR",
        "Finance"
    ]
})

encoded = pd.get_dummies(
    df,
    columns=["Department"]
)

print(encoded)