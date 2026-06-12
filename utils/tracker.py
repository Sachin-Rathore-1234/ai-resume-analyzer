import mlflow
import os

mlflow.set_experiment("resume-analyzer")

def log_run(report: dict, resume_name: str, role: str):
    """Log a pipeline run to MLflow."""
    with mlflow.start_run():

        # ── Log inputs ─────────────────────────────────────────────────
        mlflow.log_param("resume",      resume_name)
        mlflow.log_param("target_role", role)

        # ── Log metrics ────────────────────────────────────────────────
        mlflow.log_metric("ats_score",        report["ats"]["score"])
        mlflow.log_metric("missing_skills",   report["keyword_gaps"]["total_gaps"])
        mlflow.log_metric("bullets_improved", report["bullets"]["improved"])
        mlflow.log_metric("total_bullets",    report["bullets"]["total"])

        # ── Log section scores ─────────────────────────────────────────
        for bd in report["ats"]["breakdown"]:
            mlflow.log_metric(f"score_{bd['section']}", bd["score"])

        print("📊 [MLflow] Run logged successfully")