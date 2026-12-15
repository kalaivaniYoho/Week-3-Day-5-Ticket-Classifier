import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

train = pd.read_csv("../TASK_1 first half/train.csv")
val = pd.read_csv("../TASK_1 first half/validation.csv")

for label in ["category", "priority"]:
    baseline = joblib.load(label + "_model.joblib")
    old_pred = baseline.predict(val["text"])

    model = Pipeline([
        ("features", FeatureUnion([
            ("word", baseline.named_steps["tfidf"]),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5)))
        ])),
        ("model", LogisticRegression(max_iter=1000, C=baseline.named_steps["model"].C))
    ])

    model.fit(train["text"], train[label])
    pred = model.predict(val["text"])

    print(label.capitalize())
    print("Baseline accuracy:", accuracy_score(val[label], old_pred))
    print("Combined accuracy:", accuracy_score(val[label], pred))
    print("Baseline F1:", f1_score(val[label], old_pred, average="macro"))
    print("Combined F1:", f1_score(val[label], pred, average="macro"))
