from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = [
    "free money",
    "free prize",
    "win free cash",
    "meeting tomorrow",
    "project meeting",
    "team meeting"
]

labels = [
    1,
    1,
    1,
    0,
    0,
    0
]

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(texts)

model = MultinomialNB()

model.fit(X, labels)

prediction = model.predict(
    vectorizer.transform(
        ["free prize"]
    )
)

print(prediction)