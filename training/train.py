import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

# MLflow setup
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("HDFS_Log_Anomaly_Detection")

# Load dataset
df = pd.read_csv("data/HDFS_2k.log_structured.csv")

df["combined"] = (
    df["EventTemplate"].astype(str) + " " +
    df["Level"].astype(str) + " " +
    df["Component"].astype(str)
)

X = df["combined"]

# ✅ Pipeline (THIS IS THE FIX)
pipeline = Pipeline(
    steps=[
        ("vectorizer", TfidfVectorizer(max_features=3000)),
        ("model", IsolationForest(
            n_estimators=100,
            contamination=0.02,
            random_state=42
        ))
    ]
)

with mlflow.start_run():
    pipeline.fit(X)

    preds = pipeline.predict(X)
    anomaly_ratio = (preds == -1).mean()

    mlflow.log_param("model", "IsolationForest + TFIDF Pipeline")
    mlflow.log_metric("anomaly_ratio", anomaly_ratio)

    # ✅ Log ONE artifact
    mlflow.sklearn.log_model(pipeline, "model")

    print("Training complete")
    print("Anomaly ratio:", anomaly_ratio)
