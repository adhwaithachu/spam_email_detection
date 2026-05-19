import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Program Started")

data = pd.read_csv("spam.csv")

data.columns = ['label', 'message']

data['label'] = data['label'].map({'ham': 0, 'spam': 1})

tfidf = TfidfVectorizer()

X = tfidf.fit_transform(data['message'])

y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

message = ["Congratulations! You won a free iPhone"]

message_vector = tfidf.transform(message)

result = model.predict(message_vector)

if result[0] == 1:
    print("Spam Message")
else:
    print("Not Spam")
