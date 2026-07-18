import numpy as np

from statistics import mode

marks = np.array([70, 80, 90, 100])

print(np.mean(marks)) #Average Value

print(np.median(marks)) #Middle Value

#print(mode(marks))

sizes = ["M","L","M","S","M"]

print(mode(sizes)) # Most Frequent

print(np.var(marks)) #Variance helps us measure consistency.
#How Variance Calculates internally
#Step 1: Find the mean
#Step 2: Find distance from mean
#Step 3: Square the Differences (Squaring makes every value positive.)
#Step 4: Average the Squared Differences

print(np.std(marks)) #Standard Deviation, take the square root of the variance.

marks = np.array([60,70,80,90,100])

print(np.percentile(marks, 90))