import numpy as np

from statistics import mode

marks = np.array([70, 80, 90, 100])

print(np.mean(marks)) #Average Value

print(np.median(marks)) #Middle Value

#print(mode(marks))

sizes = ["M","L","M","S","M"]

print(mode(sizes)) # Most Frequent

print(np.var(marks))
