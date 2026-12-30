import json
import time
import logging
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient

# Temporarily disabled (SHAP evaluation plots):
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import shap

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    mean_absolute_percentage_error
)
from scipy.stats import skew

try:
    from backend.src.models.mlflow_utils import (
        configure_mlflow,
        start_pipeline_stage_run
    )
except ImportError:
    from mlflow_utils import (
        configure_mlflow,
        start_pipeline_stage_run
    )


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)


TARGET = "time_taken"
REGISTERED_MODEL_NAME = "FoodDeliveryTimeModel"
CANDIDATE_ALIAS = "candidate"


def load_data(path: Path) -> pd.DataFrame:
    logger.info(f"Loading dataset from {path}")
    if not path.exists():
        logger.error(f"Dataset not found at {path}")
        raise FileNotFoundError(path)

    try:
        df = pd.read_csv(path, engine="pyarrow")
        logger.info(f"Dataset loaded successfully with shape {df.shape}")
        return df
    except Exception:
        logger.exception("Failed to load dataset")
        raise


def split_xy(df: pd.DataFrame, target: str):
    if target not in df.columns:
        logger.error(f"Target column '{target}' not found")
        raise ValueError(f"Target column '{target}' not found")

    X = df.drop(columns=[target])
    y = df[target]
    logger.debug(f"Features shape: {X.shape}, Target shape: {y.shape}")
    return X, y


def compute_metrics(y_true, y_pred, prefix=""):
    residuals = y_true - y_pred
    abs_residuals = np.abs(residuals)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    metrics = {
        f"{prefix}MAE": round(mean_absolute_error(y_true, y_pred), 4),
        f"{prefix}RMSE": round(rmse, 4),
        f"{prefix}R2": round(r2_score(y_true, y_pred), 4),
        f"{prefix}MedianAE": round(median_absolute_error(y_true, y_pred), 4),
        f"{prefix}MAPE": round(mean_absolute_percentage_error(y_true, y_pred), 4),
        f"{prefix}Max_Error": round(float(np.max(abs_residuals)), 4),
        f"{prefix}Error_Mean": round(float(np.mean(residuals)), 4),
        f"{prefix}Error_Std": round(float(np.std(residuals)), 4),
        f"{prefix}Error_Skewness": round(float(skew(residuals)), 4),
        f"{prefix}P90_Error": round(float(np.percentile(abs_residuals, 90)), 4),
        f"{prefix}P95_Error": round(float(np.percentile(abs_residuals, 95)), 4)
    }

    logger.debug(f"{prefix}metrics calculated successfully")
    return metrics


def compute_generalization_gap(train_metrics: dict, test_metrics: dict):
    gap = {}
    for key in train_metrics:
        metric_name = key.replace("train_", "")
        test_key = f"test_{metric_name}"
        if test_key in test_metrics:
            gap[f"gap_{metric_name}"] = round(
                test_metrics[test_key] - train_metrics[key],
                4
            )
    logger.debug("Generalization gap metrics calculated")
    return gap


# Temporarily disabled (SHAP Explainable AI evaluation):
# def generate_shap_evaluation_artifacts(model, X_test: pd.DataFrame, save_dir: Path) -> dict:
#     """
#     Computes SHAP values on test set sample, generates beeswarm, bar, and waterfall plots,
#     and returns aggregated feature importance metrics and file paths for MLflow logging.
#     """
#     save_dir.mkdir(parents=True, exist_ok=True)
#     logger.info("Computing SHAP values on test sample for explainable AI evaluation")
#
#     sk_model = model
#     if hasattr(model, "_model_impl") and hasattr(model._model_impl, "sklearn_model"):
#         sk_model = model._model_impl.sklearn_model
#
#     if hasattr(sk_model, "regressor_"):
#         pipeline = sk_model.regressor_
#     elif hasattr(sk_model, "named_steps"):
#         pipeline = sk_model
#     else:
#         logger.warning("Model architecture does not expose named_steps. Skipping SHAP generation.")
#         return {}
#
#     try:
#         preprocessor = pipeline.named_steps["preprocessor"]
#         stacking = pipeline.named_steps["regressor"]
#         target_transformer = getattr(sk_model, "transformer_", None)
#         sample_size = min(300, len(X_test))
#         X_sample = X_test.sample(n=sample_size, random_state=42)
#         X_trans = preprocessor.transform(X_sample)
#         background_df = X_test.sample(n=min(100, len(X_test)), random_state=7)
#         background_trans = preprocessor.transform(background_df)
#         if hasattr(X_trans, "toarray"):
#             X_trans = X_trans.toarray()
#         if hasattr(background_trans, "toarray"):
#             background_trans = background_trans.toarray()
#         X_trans = np.asarray(X_trans, dtype=float)
#         background_trans = np.asarray(background_trans, dtype=float)
#         feature_names = list(preprocessor.get_feature_names_out())
#
#         # Explain the complete stacking regressor, including its final
#         # meta-estimator, rather than only one base learner.
#         def predict_public_minutes(transformed):
#             predictions = np.asarray(stacking.predict(transformed), dtype=float).reshape(-1)
#             if target_transformer is not None:
#                 predictions = np.asarray(
#                     target_transformer.inverse_transform(predictions.reshape(-1, 1)),
#                     dtype=float,
#                 ).reshape(-1)
#             return predictions
#
#         explainer = shap.Explainer(
#             predict_public_minutes,
#             background_trans,
#             feature_names=feature_names,
#             algorithm="permutation",
#         )
#         max_evals = max(2 * len(feature_names) + 1, 10 * len(feature_names))
#         shap_explanation = explainer(X_trans, max_evals=max_evals)
#         shap_explanation.feature_names = feature_names
#
#         # 1. Generate SHAP Beeswarm Plot
#         beeswarm_path = save_dir / "shap_beeswarm.png"
#         plt.figure(figsize=(12, 7))
#         shap.plots.beeswarm(shap_explanation, max_display=15, show=False)
#         plt.title("SHAP Beeswarm: Feature Value Impact on Delivery Time", fontsize=12, pad=12)
#         plt.tight_layout()
#         plt.savefig(beeswarm_path, dpi=160, bbox_inches="tight")
#         plt.close()
#         logger.info(f"SHAP beeswarm saved to {beeswarm_path}")
#
#         # 2. Generate SHAP Global Feature Importance Bar Plot
#         bar_path = save_dir / "shap_feature_importance.png"
#         plt.figure(figsize=(10, 6))
#         shap.plots.bar(shap_explanation, max_display=12, show=False)
#         plt.title("SHAP Global Feature Importance (Mean |SHAP Value|)", fontsize=12, pad=12)
#         plt.tight_layout()
#         plt.savefig(bar_path, dpi=160, bbox_inches="tight")
#         plt.close()
#         logger.info(f"SHAP importance bar plot saved to {bar_path}")
#
#         # 3. Generate Example Waterfall Plot (for first test instance)
#         waterfall_path = save_dir / "shap_waterfall_example.png"
#         plt.figure(figsize=(10, 6))
#         shap.plots.waterfall(shap_explanation[0], max_display=10, show=False)
#         plt.title("SHAP Local Attribution Waterfall (Sample Order)", fontsize=12, pad=12)
#         plt.tight_layout()
#         plt.savefig(waterfall_path, dpi=160, bbox_inches="tight")
#         plt.close()
#         logger.info(f"SHAP waterfall plot saved to {waterfall_path}")
#
#         # 4. Compute aggregated semantic importance
#         mean_abs_raw = np.abs(shap_explanation.values).mean(axis=0)
#         feat_importance_dict = dict(zip(feature_names, [float(v) for v in mean_abs_raw]))
#
#         semantic_groups = {
#             "traffic_density": sum(v for k, v in feat_importance_dict.items() if k == "traffic_density"),
#             "distance": sum(v for k, v in feat_importance_dict.items() if k == "distance"),
#             "rider_ratings": sum(v for k, v in feat_importance_dict.items() if k == "rider_ratings"),
#             "weather": sum(v for k, v in feat_importance_dict.items() if k.startswith("weather_")),
#             "multiple_deliveries": sum(v for k, v in feat_importance_dict.items() if k == "multiple_deliveries"),
#             "vehicle_condition": sum(v for k, v in feat_importance_dict.items() if k == "vehicle_condition"),
#             "rider_age": sum(v for k, v in feat_importance_dict.items() if k == "rider_age"),
#             "vehicle_type": sum(v for k, v in feat_importance_dict.items() if k.startswith("vehicle_type_")),
#             "festival": sum(v for k, v in feat_importance_dict.items() if k.startswith("festival_")),
#             "time_window": sum(v for k, v in feat_importance_dict.items() if k.startswith("time_of_day_") or k.startswith("day_name_")),
#             "city_type": sum(v for k, v in feat_importance_dict.items() if k.startswith("city_type_"))
#         }
#
#         total_semantic_imp = sum(semantic_groups.values()) or 1.0
#         ranked_semantic = []
#         semantic_metrics = {}
#
#         for rank, (group_name, imp_val) in enumerate(sorted(semantic_groups.items(), key=lambda x: x[1], reverse=True), 1):
#             pct = round((imp_val / total_semantic_imp) * 100.0, 2)
#             ranked_semantic.append({
#                 "rank": rank,
#                 "feature": group_name,
#                 "importance_score": round(imp_val, 4),
#                 "importance_percentage": pct
#             })
#             semantic_metrics[f"shap_importance_{group_name}_pct"] = pct
#
#         json_path = save_dir / "shap_global_importance.json"
#         shap_report = {
#             "xai_engine": "SHAP_PermutationExplainer_full_stacking",
#             "feature_schema": "city_type_direct_input",
#             "sample_size": sample_size,
#             "feature_count": len(feature_names),
#             "ranking": ranked_semantic,
#             "raw_features": sorted(
#                 [{"feature": k, "mean_abs_shap": round(v, 4)} for k, v in feat_importance_dict.items()],
#                 key=lambda x: x["mean_abs_shap"],
#                 reverse=True
#             )
#         }
#
#         with open(json_path, "w", encoding="utf-8") as f:
#             json.dump(shap_report, f, indent=4)
#
#         return {
#             "beeswarm_path": beeswarm_path,
#             "bar_path": bar_path,
#             "waterfall_path": waterfall_path,
#             "json_path": json_path,
#             "metrics": semantic_metrics
#         }
#     except Exception as exc:
#         logger.warning(f"Failed to generate SHAP evaluation artifacts: {exc}")
#         return {}


def main():
    try:
        configure_mlflow()
        client = MlflowClient()

        root_path = Path(__file__).resolve().parents[2]
        train_path = root_path / "data" / "processed" / "train.csv"
        test_path = root_path / "data" / "processed" / "test.csv"
        reports_dir = root_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = reports_dir / "metrics.json"

        logger.info("Loading candidate/production model from registry")
        evaluated_alias = CANDIDATE_ALIAS
        try:
            model_version_obj = client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME,
                CANDIDATE_ALIAS
            )
            version_number = str(model_version_obj.version)
        except Exception:
            try:
                model_version_obj = client.get_model_version_by_alias(
                    REGISTERED_MODEL_NAME,
                    "production"
                )
                version_number = str(model_version_obj.version)
                evaluated_alias = "production"
            except Exception:
                version_number = "1"
                evaluated_alias = "production"

        logger.info(f"Evaluating model version {version_number} with alias '{evaluated_alias}'")

        local_model_path = root_path / "models" / "stacking_lgb_rf_pipeline.joblib"
        if not local_model_path.exists():
            local_model_path = root_path / "models" / "stacking_cat_rf_pipeline.joblib"

        try:
            model = mlflow.pyfunc.load_model(
                f"models:/{REGISTERED_MODEL_NAME}@{evaluated_alias}"
            )
        except Exception as err:
            if local_model_path.exists():
                import joblib
                logger.warning(
                    f"MLflow model load fallback to local artifact {local_model_path}: {err}"
                )
                model = joblib.load(local_model_path)
            else:
                raise

        train_df = load_data(train_path)
        test_df = load_data(test_path)

        X_train, y_train = split_xy(train_df, TARGET)
        X_test, y_test = split_xy(test_df, TARGET)

        logger.info("Generating predictions and computing metrics")
        eval_start = time.time()
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        eval_duration = time.time() - eval_start

        train_metrics = compute_metrics(y_train, y_train_pred, "train_")
        test_metrics = compute_metrics(y_test, y_test_pred, "test_")
        gap_metrics = compute_generalization_gap(train_metrics, test_metrics)

        final_metrics = {
            "model_version": version_number,
            "evaluation_duration_seconds": round(eval_duration, 4),
            **train_metrics,
            **test_metrics,
            **gap_metrics
        }

        with open(metrics_path, "w") as file:
            json.dump(final_metrics, file, indent=4)
        logger.info(f"Metrics saved locally at {metrics_path}")

        # Temporarily disabled (Explainable AI / SHAP evaluation artifacts):
        # shap_artifacts = generate_shap_evaluation_artifacts(model, X_test, reports_dir)
        #
        # # Copy global importance to artifacts directory for production serving
        # artifacts_dir = root_path / "artifacts"
        # artifacts_dir.mkdir(parents=True, exist_ok=True)
        # if "json_path" in shap_artifacts and shap_artifacts["json_path"].exists():
        #     import shutil
        #     shutil.copy(shap_artifacts["json_path"], artifacts_dir / "global_shap_importance.json")

        # Start nested Stage 02 evaluation run under parent pipeline
        with start_pipeline_stage_run(
            stage_name="Model_Evaluation",
            stage_number="02",
            tags={
                "evaluated_model_version": version_number,
                "evaluated_alias": evaluated_alias,
                "model_name": REGISTERED_MODEL_NAME,
                # "xai_engine": "SHAP_PermutationExplainer_full_stacking"
            }
        ) as eval_run:
            logger.info(f"Logging evaluation metrics to Stage 02 run (ID: {eval_run.info.run_id})")

            numeric_metrics = {
                k: v for k, v in final_metrics.items()
                if isinstance(v, (int, float))
            }
            mlflow.log_metrics(numeric_metrics)

            # Temporarily disabled (SHAP semantic feature importance metrics):
            # if "metrics" in shap_artifacts and shap_artifacts["metrics"]:
            #     mlflow.log_metrics(shap_artifacts["metrics"])

            mlflow.log_param("train_samples", len(train_df))
            mlflow.log_param("test_samples", len(test_df))
            mlflow.log_param("evaluated_version", version_number)
            mlflow.log_param("evaluation_data_path", str(test_path))
            # mlflow.log_param("shap_explainer", "Permutation SHAP on full stacking regressor")
            # mlflow.log_param("shap_sample_size", min(300, len(X_test)))
            mlflow.log_artifact(str(root_path / "params.yaml"), artifact_path="configuration")

            # Log metrics.json as a run artifact
            mlflow.log_artifact(str(metrics_path), artifact_path="evaluation_reports")

            # Temporarily disabled (SHAP diagrams and explanation reports):
            # if "beeswarm_path" in shap_artifacts and shap_artifacts["beeswarm_path"].exists():
            #     mlflow.log_artifact(str(shap_artifacts["beeswarm_path"]), artifact_path="explainability_plots")
            # if "bar_path" in shap_artifacts and shap_artifacts["bar_path"].exists():
            #     mlflow.log_artifact(str(shap_artifacts["bar_path"]), artifact_path="explainability_plots")
            # if "waterfall_path" in shap_artifacts and shap_artifacts["waterfall_path"].exists():
            #     mlflow.log_artifact(str(shap_artifacts["waterfall_path"]), artifact_path="explainability_plots")
            # if "json_path" in shap_artifacts and shap_artifacts["json_path"].exists():
            #     mlflow.log_artifact(str(shap_artifacts["json_path"]), artifact_path="explainability_reports")

            mlflow.set_tag("evaluation_status", "COMPLETED")

        logger.info("Stage 02: Model Evaluation completed successfully")

    except Exception:
        logger.exception("Model evaluation pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
