import joblib
import gradio as gr

model = joblib.load("artifacts/model.pkl")
vectorizer = joblib.load("artifacts/vectorizer.pkl")

CRITICAL_KEYWORDS = [
    "kernel panic",
    "memory corruption",
    "node halted",
    "disk failure",
    "io error",
    "system halted",
    "node dead",
    "crash"
]

THRESHOLD = -0.02

def predict_log(log_text):
    log_lower = log_text.lower()

    # 🔥 RULE-BASED OVERRIDE
    for kw in CRITICAL_KEYWORDS:
        if kw in log_lower:
            return "🚨 ANOMALY DETECTED (Rule-Based)", "OVERRIDE"

    # 🤖 ML-BASED
    X = vectorizer.transform([log_text])
    score = model.decision_function(X)[0]

    if score < THRESHOLD:
        return "🚨 ANOMALY DETECTED (ML)", f"{score:.4f}"
    else:
        return "✅ NORMAL LOG", f"{score:.4f}"

demo = gr.Interface(
    fn=predict_log,
    inputs=gr.Textbox(lines=3, label="Log Message"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Anomaly Score")
    ],
    title="Isolation Forest – Log Anomaly Detection",
    description="Hybrid ML + Rule-based anomaly detection (MLflow tracked)"
)

demo.launch()
