import time
import torch
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

train = pd.read_csv("../TASK_1 first half/train.csv")
val = pd.read_csv("../TASK_1 first half/validation.csv")
test = pd.read_csv("../TASK_1 first half/test.csv")

labels = sorted(train["category"].unique())
label_map = {name: i for i, name in enumerate(labels)}

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def prepare(df):
    data = Dataset.from_dict({
        "text": df["text"].tolist(),
        "labels": df["category"].map(label_map).tolist()
    })
    return data.map(
        lambda x: tokenizer(x["text"], padding="max_length", truncation=True, max_length=48),
        batched=True
    )

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(labels),
    id2label=dict(enumerate(labels)),
    label2id=label_map
)

def metrics(result):
    pred = result.predictions.argmax(axis=1)
    return {
        "accuracy": accuracy_score(result.label_ids, pred),
        "macro_f1": f1_score(result.label_ids, pred, average="macro")
    }

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=5e-5,
    save_strategy="no",
    report_to="none",
    seed=42
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=prepare(train),
    eval_dataset=prepare(val),
    compute_metrics=metrics
)

start = time.perf_counter()
trainer.train()
training_time = time.perf_counter() - start

results = []

for name, df in [("Validation", val), ("Test", test)]:
    data = prepare(df)
    start = time.perf_counter()
    output = trainer.predict(data)
    elapsed = time.perf_counter() - start

    results.append({
        "Model": "DistilBERT",
        "Split": name,
        "Accuracy": output.metrics["test_accuracy"],
        "Macro F1": output.metrics["test_macro_f1"],
        "Training time (s)": training_time,
        "Inference per ticket (ms)": elapsed * 1000 / len(df)
    })

pd.DataFrame(results).to_csv("distilbert_results.csv", index=False)
trainer.save_model("saved_model")
tokenizer.save_pretrained("saved_model")

print(pd.DataFrame(results).to_string(index=False))
