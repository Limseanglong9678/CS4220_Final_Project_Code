# CS4220_Final_Project_Code
# GPU-Accelerated Tweet Sentiment Detection

## Project Overview

This project compares CPU-based and GPU-based tweet sentiment classification using the NCSA Delta GPU system.

The project demonstrates a GPU acceleration pipeline for Natural Language Processing (NLP) using PyTorch and CUDA.

---

## Project Idea

Social media platforms generate massive amounts of text data every day. Sentiment analysis helps identify emotions and opinions from tweets.

This project implements:
- CPU Logistic Regression baseline
- GPU-accelerated neural network
- TF-IDF vectorization
- CUDA-based training and inference

---

## Technologies Used

- Python
- pandas
- scikit-learn
- PyTorch
- CUDA
- NCSA Delta GPU Cluster

---

## GPU Pipeline

Dataset
→ Text Cleaning
→ TF-IDF Vectorization
→ Tensor Conversion
→ GPU Memory Transfer
→ Neural Network Training
→ Prediction & Evaluation

---

## Required Packages

Install dependencies:

```bash
pip install pandas scikit-learn torch numpy
```

---

## Hardware / Environment

Recommended environment:
- NCSA Delta GPU system
- CUDA-enabled GPU node
- Python 3

GPU node command:

```bash
srun --account=bchn-delta-gpu \
--partition=gpuA40x4-interactive \
--nodes=1 \
--gpus-per-node=1 \
--tasks=1 \
--tasks-per-node=16 \
--cpus-per-task=1 \
--mem=20g \
--pty bash
```

---

## Dataset

Dataset file required:

```text
tweet_emotions.csv
```

Required columns:
- `content`
- `sentiment`

---

## How to Run

Run the project:

```bash
python3 tweet_gpu_project.py
```

---

## Main Code Location

Main implementation:

```text
tweet_gpu_project.py
```

Important sections:
- `clean_text()` → tweet preprocessing
- `SentimentNN` → GPU neural network
- CPU Logistic Regression section
- GPU CUDA training section
- Custom tweet testing section

---

## Example Output

The program prints:
- CPU accuracy
- GPU accuracy
- Precision / Recall / F1-score
- CPU runtime
- GPU runtime
- Custom tweet predictions

Example custom tweets:
- "I love Cal Poly Pomona"
- "This assignment is frustrating"

---

## Results

The GPU implementation successfully demonstrates:
- CUDA tensor transfer
- GPU neural network training
- GPU inference
- CPU vs GPU runtime comparison

---

## Key Takeaway

This project demonstrates a complete GPU-accelerated machine learning workflow for tweet sentiment analysis using PyTorch and CUDA.
