import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay

train = pd.read_csv("../TASK_1 first half/train.csv")
val = pd.read_csv("../TASK_1 first half/validation.csv")

params = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "model__C": [0.1, 1, 10]
}

errors = []

for label in ["category", "priority"]:
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    search = GridSearchCV(pipeline, params, cv=5, scoring="f1_macro")
    search.fit(train["text"], train[label])

    model = search.best_estimator_
    pred = model.predict(val["text"])

    print(label.capitalize())
    print("Best parameters:", search.best_params_)
    print("Accuracy:", round(accuracy_score(val[label], pred), 4))
    print("Macro F1:", round(f1_score(val[label], pred, average="macro"), 4))

    ConfusionMatrixDisplay.from_predictions(val[label], pred, cmap="Blues")
    plt.tight_layout()
    plt.savefig(label + "_confusion.png")
    plt.close()

    joblib.dump(model, label + "_model.joblib")

    confidence = model.predict_proba(val["text"]).max(axis=1)

    for i in range(len(val)):
        errors.append({
            "text": val["text"].iloc[i],
            "label": label,
            "actual": val[label].iloc[i],
            "predicted": pred[i],
            "confidence": confidence[i],
            "incorrect": pred[i] != val[label].iloc[i]
        })

confusing = pd.DataFrame(errors)
confusing = confusing.sort_values(
    ["incorrect", "confidence"], ascending=[False, True]
).head(10)

confusing["reason"] = confusing["incorrect"].map({
    True: "Possible overlap between label patterns",
    False: "Correct prediction but relatively low confidence"
})

confusing.to_csv("confusing_tickets.csv", index=False)
print("\n10 most confusing predictions:")
print(confusing.to_string(index=False))
