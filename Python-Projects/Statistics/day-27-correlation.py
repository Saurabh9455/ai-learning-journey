import pandas as pd

df = pd.DataFrame({
    "Hours":[1,2,3,4,5],
    "Marks":[35,45,60,72,84]
})

print(df.corr(numeric_only=True))

#Correlation is to identify how one affect other
#As study hours increase, marks also increase.This suggests a positive correlation.
#Negative Correlation, As one increases, the other decreases.
#No Correlation, Usually unrelated.
#Why Does ML Use Correlation?
#Before training a model, we ask, Which features are useful?
#If a feature has almost no relationship with the target, it may contribute little to prediction.
#Correlation is one tool that helps us explore this.