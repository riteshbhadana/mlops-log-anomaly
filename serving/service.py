import mlflow
import bentoml
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

# -----------------------------
# MLflow connection
# -----------------------------
mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

experiment = client.get_experiment_by_name("HDFS_Log_Anomaly_Detection")
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["start_time DESC"],
    max_results=1,
)

if not runs:
    raise RuntimeError("No MLflow runs found. Train the model first.")

run_id = runs[0].info.run_id

pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

# -----------------------------
# API Schemas
# -----------------------------
class InputPayload(BaseModel):
    log: str

class RequestSchema(BaseModel):
    input: InputPayload

class ResponseSchema(BaseModel):
    anomaly: bool

# -----------------------------
# BentoML Service (v1.4+)
# -----------------------------
@bentoml.service(name="log_anomaly_service")
class LogAnomalyService:

    @bentoml.api
    def predict(self, request: RequestSchema) -> ResponseSchema:
        text = request.input.log
        pred = pipeline.predict([text])[0]
        return ResponseSchema(anomaly=bool(pred == -1))
