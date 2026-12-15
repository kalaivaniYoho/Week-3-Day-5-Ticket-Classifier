import pandas as pd
from itertools import product
from sklearn.model_selection import train_test_split

issues = {
    "Billing": ["charged twice", "wrong invoice", "refund not received", "incorrect payment", "unexpected charge"],
    "Account": ["forgot password", "account locked", "cannot log in", "email not updated", "password reset failed"],
    "Technical": ["app keeps crashing", "page not loading", "server error", "upload failed", "screen freezes"],
    "Delivery": ["order delayed", "package missing", "wrong item received", "tracking not updated", "delivery failed"],
    "General": ["need product details", "need subscription information", "need policy details", "have a service question", "need contact information"]
}

priorities = {
    "High": ["need immediate help", "urgent please resolve"],
    "Medium": ["please resolve today", "need help soon"],
    "Low": ["no hurry", "when possible"]
}

starts = ["hello", "hi team", "please help", "good morning"]

rows = []

for category, problems in issues.items():
    for priority, endings in priorities.items():
        for problem, ending, start in product(problems, endings, starts):
            rows.append([f"{start}, {problem}, {ending}", category, priority])

df = pd.DataFrame(rows, columns=["text", "category", "priority"])
df["text"] = df["text"].str.lower().str.strip()
df = df.drop_duplicates()

labels = df["category"] + "_" + df["priority"]

train, remaining = train_test_split(
    df, test_size=0.30, random_state=42, stratify=labels
)

labels = remaining["category"] + "_" + remaining["priority"]

val, test = train_test_split(
    remaining, test_size=0.5, random_state=42, stratify=labels
)

df.to_csv("tickets.csv", index=False)
train.to_csv("train.csv", index=False)
val.to_csv("validation.csv", index=False)
test.to_csv("test.csv", index=False)

print("Total tickets:", len(df))
print("\nCategory counts:\n", df["category"].value_counts())
print("\nPriority counts:\n", df["priority"].value_counts())
print("\nTraining:", len(train))
print("Validation:", len(val))
print("Testing:", len(test))
