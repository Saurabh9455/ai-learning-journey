from sklearn.preprocessing import LabelEncoder

import pandas as pd

df = pd.DataFrame({
    "Department": [
        "IT",
        "HR",
        "Finance",
        "IT",
        "Finance"
    ]
})

encoder = LabelEncoder()

df["Department_Encoded"] = encoder.fit_transform(df["Department"]) 

print(df)