import time
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, f1_score

train = pd.read_csv("../TASK_1 first half/train.csv")
val = pd.read_csv("../TASK_1 first half/validation.csv")
test = pd.read_csv("../TASK_1 first half/test.csv")

model = joblib.load("../TASK_2 first half/category_model.joblib")

start = time.perf_counter()
model.fit(train["text"], train["category"])
training_time = time.perf_counter() - start

results = []

for name, df in [("Validation", val), ("Test", test)]:
    start = time.perf_counter()
    pred = model.predict(df["text"])
    elapsed = time.perf_counter() - start

    results.append({
        "Model": "TF-IDF + Logistic Regression",
        "Split": name,
        "Accuracy": accuracy_score(df["category"], pred),
        "Macro F1": f1_score(df["category"], pred, average="macro"),
        "Training time (s)": training_time,
        "Inference per ticket (ms)": elapsed * 1000 / len(df)
    })

baseline = pd.DataFrame(results)
bert = pd.read_csv("distilbert_results.csv")

comparison = pd.concat([baseline, bert], ignore_index=True).round(4)
comparison.to_csv("comparison.csv", index=False)

print(comparison.to_string(index=False))
