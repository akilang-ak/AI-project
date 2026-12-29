
import os
import re
import json
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

random.seed(42)
np.random.seed(42)

os.makedirs("nlp/models", exist_ok=True)
os.makedirs("nlp/reports", exist_ok=True)
os.makedirs("nlp/charts", exist_ok=True)

print("=" * 55)
print(" DAY 3 - NATURAL LANGUAGE PROCESSING")
print(" ENTERPRISE AI CUSTOMER INTELLIGENCE PLATFORM")
print("=" * 55)

print("\n1. Loading ticket dataset...")

ticket_file = "data/raw/tickets.json"

if not os.path.exists(ticket_file):
    raise FileNotFoundError("tickets.json not found in data/raw folder.")

df = pd.read_json(ticket_file)

required_columns = [
    "ticket_id", "customer_id", "category",
    "priority", "status"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

df = df.dropna(subset=["category"]).copy()
df["category"] = df["category"].astype(str)

print("Total tickets:", len(df))
print("Ticket categories:", df["category"].nunique())

print("\n2. Generating sample ticket messages...")

templates = {
    "Account": [
        "I cannot log in to my account.",
        "Please help me reset my account password.",
        "My account is locked and I need assistance.",
        "I have a problem updating my profile."
    ],
    "Billing": [
        "I was charged an incorrect amount.",
        "Please explain the payment on my bill.",
        "My invoice contains an error.",
        "I need help with my billing statement."
    ],
    "Delivery": [
        "My order has not been delivered.",
        "Please check my delayed shipment.",
        "I want to know my delivery status.",
        "My package has not arrived yet."
    ],
    "Technical": [
        "The application is not working properly.",
        "I am getting an error while using the website.",
        "The system keeps crashing.",
        "I need technical support for this issue."
    ],
    "Product": [
        "The product is not working correctly.",
        "I received a damaged product.",
        "I need information about this product.",
        "The product quality is not satisfactory."
    ],
    "Refund": [
        "I have not received my refund.",
        "Please process my refund request.",
        "I want to return the product and get my money back.",
        "My refund is still pending."
    ]
}

def create_message(category):
    options = templates.get(
        category,
        [
            f"I need help with my {category} issue.",
            f"Please resolve my {category} problem.",
            f"I need customer support for {category}."
        ]
    )
    return random.choice(options)

df["message"] = df["category"].apply(create_message)

message_file = "nlp/reports/generated_ticket_messages.csv"
df.to_csv(message_file, index=False)

print("Sample messages generated:", len(df))
print("Saved:", message_file)

print("\n3. Training ticket classification model...")

X = df["message"].astype(str)
y = df["category"].astype(str)

vectorizer = TfidfVectorizer(lowercase=True,ngram_range=(1, 2),max_features=1000)

X_vectorized = vectorizer.fit_transform(X)

model = LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42)

model.fit(X_vectorized, y)

predictions = model.predict(X_vectorized)
accuracy = accuracy_score(y, predictions)

joblib.dump(vectorizer, "nlp/models/tfidf_vectorizer.pkl")
joblib.dump(model, "nlp/models/ticket_classifier.pkl")

df["predicted_category"] = predictions
df.to_csv("nlp/reports/ticket_predictions.csv", index=False)

print("Model training completed.")
print(f"Training accuracy: {accuracy:.2%}")
print("Saved classification model.")

new_message = ["I cannot access my account password"]
new_vector = vectorizer.transform(new_message)
new_prediction = model.predict(new_vector)[0]

print("Example message:", new_message[0])
print("Predicted category:", new_prediction)

plt.figure(figsize=(8, 5))
df["category"].value_counts().plot(kind="bar")
plt.title("Customer Support Ticket Categories")
plt.xlabel("Category")
plt.ylabel("Number of Tickets")
plt.tight_layout()
plt.savefig("nlp/charts/ticket_categories.png")
plt.close()

print("\n4. Extracting named entities...")

sample_text = """
Hello, my name is Arun.
My email is arun@example.com.
Please call me at 9876543210.
My order number is ORD12345.
"""

entities = []

patterns = {
    "EMAIL": r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"\b\d{10}\b",
    "ORDER_ID": r"\bORD\d+\b"
}

for entity_type, pattern in patterns.items():
    matches = re.findall(pattern, sample_text)

    for match in matches:
        entities.append({
            "entity_type": entity_type,
            "entity_value": match
        })

entities_df = pd.DataFrame(entities,columns=["entity_type", "entity_value"])

entities_df.to_csv("nlp/reports/ner_entities.csv",index=False)

for entity in entities:
    print(entity["entity_type"], ":", entity["entity_value"])

print("NER results saved.")

print("\n5. Training PyTorch classification model...")

try:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)

    count_vectorizer = CountVectorizer()
    X_count = count_vectorizer.fit_transform(X).toarray()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_tensor = torch.tensor(X_count, dtype=torch.float32)

    y_tensor = torch.tensor(y_encoded, dtype=torch.long)

    class NeuralNetwork(nn.Module):
        def __init__(self, input_size, output_size):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_size, 32),
                nn.ReLU(),
                nn.Linear(32, output_size)
            )

        def forward(self, x):
            return self.network(x)

    neural_model = NeuralNetwork(X_count.shape[1],len(label_encoder.classes_))

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(neural_model.parameters(),lr=0.01)

    for epoch in range(100):
        outputs = neural_model(X_tensor)
        loss = loss_function(outputs, y_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        outputs = neural_model(X_tensor)
        predicted = torch.argmax(outputs, dim=1)
        torch_accuracy = (predicted == y_tensor).float().mean().item()

    torch.save(neural_model.state_dict(),"nlp/models/pytorch_classifier.pth")

    joblib.dump(
        {
            "vectorizer": count_vectorizer,
            "label_encoder": label_encoder,
            "input_size": X_count.shape[1]
        },
        "nlp/models/pytorch_metadata.pkl"
    )

    print("PyTorch training completed.")
    print(f"Training accuracy: {torch_accuracy:.2%}")
    print("PyTorch model saved.")

except Exception as error:
    print("PyTorch task skipped:", error)


print("\n6. Generating ticket analysis report...")

category_counts = df["category"].value_counts()
priority_counts = df["priority"].value_counts()
status_counts = df["status"].value_counts()

report = []
report.append("CUSTOMER SUPPORT TICKET ANALYSIS")
report.append("=" * 40)
report.append(f"Total tickets: {len(df)}")

report.append("\nCATEGORY SUMMARY")
report.extend([f"{key}: {value}" for key, value in category_counts.items()])

report.append("\nPRIORITY SUMMARY")
report.extend([f"{key}: {value}" for key, value in priority_counts.items()])

report.append("\nSTATUS SUMMARY")
report.extend([f"{key}: {value}" for key, value in status_counts.items()])

report.append("\nNote: Messages are synthetically generated for demonstration.")

report_text = "\n".join(report)

with open("nlp/reports/customer_document_analysis.txt","w",encoding="utf-8") as file:
    file.write(report_text)

print(report_text)

print("\n" + "=" * 55)
print(" DAY 3 COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nGenerated files:")
print("1. nlp/models/tfidf_vectorizer.pkl")
print("2. nlp/models/ticket_classifier.pkl")
print("3. nlp/models/pytorch_classifier.pth")
print("4. nlp/models/pytorch_metadata.pkl")
print("5. nlp/reports/generated_ticket_messages.csv")
print("6. nlp/reports/ticket_predictions.csv")
print("7. nlp/reports/ner_entities.csv")
print("8. nlp/reports/customer_document_analysis.txt")
print("9. nlp/charts/ticket_categories.png")

print("\nDAY 3 - NLP TASKS FINISHED")
