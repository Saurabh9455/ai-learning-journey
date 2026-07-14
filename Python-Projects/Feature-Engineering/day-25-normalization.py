from sklearn.preprocessing import MinMaxScaler
import pandas as pd

df = pd.DataFrame({
    "Age": [20,25,30],
    "Salary": [300000,600000,900000]
})

scaler = MinMaxScaler()

scaled = scaler.fit_transform(df)

print(scaled)