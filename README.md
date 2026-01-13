# 🚀 Log Anomaly Detection System (MLOps Project)

An end-to-end **MLOps project** for detecting anomalies in **distributed system logs (HDFS)** using **unsupervised machine learning**, with **MLflow** for experiment tracking and **BentoML** for production-grade model serving.

---

## 📌 Project Overview

Modern distributed systems generate massive volumes of logs. Manually monitoring these logs is inefficient and error-prone.  
This project builds a **production-ready anomaly detection pipeline** that:

- Learns normal log patterns automatically
- Detects unusual or anomalous log events
- Tracks experiments and artifacts
- Serves predictions via a REST API

The system is designed following **real-world MLOps practices**.

---

## 🧠 Problem Statement

> How can we automatically detect anomalous log events in large-scale distributed systems without labeled data?

### Challenges:
- Logs are unstructured text
- Anomalies are rare and unlabeled
- Model + preprocessing must stay in sync
- Deployment should be reproducible

---

## ✅ Solution Approach

We use:
- **Unsupervised learning** (Isolation Forest)
- **Text vectorization** (TF-IDF)
- **Sklearn Pipeline** to bundle preprocessing + model
- **MLflow** to track experiments and models
- **BentoML** to expose a production HTTP API

---

## 🏗️ Architecture

HDFS Logs (CSV)
│
▼
Text Preprocessing
(TF-IDF Vectorizer)
│
▼
Isolation Forest
(Anomaly Detection)
│
▼
Sklearn Pipeline
│
▼
MLflow (Model + Metric)


---

## 📊 Dataset

- **Source:** LogHub (HDFS system logs)
- **Type:** Structured log data
- **Fields used:**
  - `EventTemplate`
  - `Level`
  - `Component`

No anomaly labels are used — detection is **fully unsupervised**.

---

## 🧪 Model Details

### Algorithm
- **Isolation Forest**
  - Designed for anomaly detection
  - Works well with high-dimensional data
  - No labels required

### Pipeline
```text
Text → TF-IDF Vectorizer → Isolation Forest → Prediction

MLOps Workflow
1️⃣ Training

Train sklearn pipeline

Log model and metrics to MLflow

Track anomaly ratio

2️⃣ Experiment Tracking (MLflow)

Parameters

Metrics

Model artifacts

Run history