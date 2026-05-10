# Import required libraries
import time
import re
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from torch.utils.data import TensorDataset, DataLoader


# Text preprocessing function
# Cleans tweets before vectorization
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Feedforward Neural Network for GPU classification
class SentimentNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# Function to compute evaluation metrics
def metrics(y_true, y_pred, name):

    acc = accuracy_score(y_true, y_pred)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(f"\n{name} Metrics")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall   : {r:.4f}")
    print(f"F1-score : {f1:.4f}")


def main():

    # Load dataset
    df = pd.read_csv("tweet_emotions.csv")

    # Select tweet and sentiment columns
    text_col = "content"
    label_col = "sentiment"

    # Clean tweet text
    df[text_col] = df[text_col].apply(clean_text)

    X_text = df[text_col].values
    y_text = df[label_col].values

    # Encode emotion labels into numbers
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_text)

    # Split dataset into training and testing sets
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Convert text into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # ================= CPU BASELINE =================

    print("\nTraining CPU Logistic Regression...")

    cpu_start = time.time()

    cpu_model = LogisticRegression(max_iter=1000, n_jobs=-1)
    cpu_model.fit(X_train, y_train)

    cpu_train_time = time.time() - cpu_start

    cpu_pred = cpu_model.predict(X_test)

    metrics(y_test, cpu_pred, "CPU Logistic Regression")

    # ================= GPU IMPLEMENTATION =================

    # Detect CUDA GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\nUsing device:", device)

    # Convert TF-IDF vectors into tensors
    X_train_tensor = torch.tensor(X_train.toarray(), dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test.toarray(), dtype=torch.float32)

    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Create mini-batches for GPU training
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True
    )

    # Create neural network model on GPU
    model = SentimentNN(
        input_dim=X_train.shape[1],
        num_classes=len(encoder.classes_)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    print("\nTraining GPU Neural Network...")

    gpu_start = time.time()

    epochs = 25

    # GPU training loop
    for epoch in range(epochs):

        model.train()

        for batch_X, batch_y in train_loader:

            # Transfer tensors to GPU memory
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            loss.backward()

            optimizer.step()

        print(f"Epoch {epoch+1}/{epochs} completed")

    gpu_train_time = time.time() - gpu_start

    # GPU inference
    model.eval()

    with torch.no_grad():

        X_test_gpu = X_test_tensor.to(device)

        outputs = model(X_test_gpu)

        gpu_pred = torch.argmax(outputs, dim=1).cpu().numpy()

    metrics(y_test, gpu_pred, "GPU Neural Network")

    # Runtime comparison
    print("\n========== Runtime Comparison ==========")

    print(f"CPU Training Time: {cpu_train_time:.4f} seconds")
    print(f"GPU Training Time: {gpu_train_time:.4f} seconds")

    # Custom tweet testing
    print("\n========== Custom Tweet Testing ==========")

    custom_tweets = [
        "I love Cal Poly Pomona",
        "This assignment is frustrating"
    ]

    # Clean and vectorize custom tweets
    clean_custom = [clean_text(t) for t in custom_tweets]
    custom_vec = vectorizer.transform(clean_custom)

    # ---------- CPU custom prediction ----------
    cpu_custom_preds = cpu_model.predict(custom_vec)
    cpu_custom_labels = encoder.inverse_transform(cpu_custom_preds)

    # ---------- GPU custom prediction ----------
    custom_tensor = torch.tensor(
        custom_vec.toarray(),
        dtype=torch.float32
    ).to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(custom_tensor)
        gpu_preds = torch.argmax(outputs, dim=1).cpu().numpy()

    gpu_custom_labels = encoder.inverse_transform(gpu_preds)

    # Print both CPU and GPU predictions
    for tweet, cpu_label, gpu_label in zip(custom_tweets, cpu_custom_labels, gpu_custom_labels):
        print(f"Tweet: {tweet}")
        print(f"CPU Prediction: {cpu_label}")
        print(f"GPU Prediction: {gpu_label}")


if __name__ == "__main__":
    main()