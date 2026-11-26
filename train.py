import pandas as pd
import joblib

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, f1_score, classification_report

df = pd.read_csv("dataset/spam.csv", encoding="latin1")

print(df.columns.to_list())

X = df.drop(columns=["v1"])
y = df["v1"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

text_feature = ["v2"]

print("Training started:-")

text_pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer())
])

preprocessor = ColumnTransformer([
    ("text", text_pipeline, "v2")
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("naive_bayes", MultinomialNB())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

cf = classification_report(y_test, y_pred)

print("Classification:", cf)

joblib.dump(model, "spam_detection.pkl")

print("Model saved successfully")