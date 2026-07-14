from sklearn.preprocessing import StandardScaler

import pandas as pd

df = pd.DataFrame({
    "Age": [20,25,30],
    "Salary": [300000,600000,900000]
})

scaler = StandardScaler()

scaled = scaler.fit_transform(df)

print(scaled)