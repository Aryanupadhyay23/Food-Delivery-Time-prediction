import os

# ── Resource Optimization: Disable Multi-Process Subprocesses ────────────────
# Disabling Joblib multiprocessing and capping math library thread pools prevents
# duplicate worker processes (LokyProcess-1, LokyProcess-2, resource tracker) from spawning.
# This saves ~340 MB of RAM inside the container while keeping latency < 10ms.
os.environ["JOBLIB_MULTIPROCESSING"] = "0"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MALLOC_TRIM_THRESHOLD_"] = "65536"

# Temporarily disabled (SHAP/Evidently matplotlib cache):
# import tempfile
# if "MPLCONFIGDIR" not in os.environ:
#     _mpl_dir = os.path.join(tempfile.gettempdir(), "matplotlib_main_cache")
#     os.makedirs(_mpl_dir, exist_ok=True)
#     os.environ["MPLCONFIGDIR"] = _mpl_dir

import gc
import ctypes
import asyncio
import logging
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager
# Temporarily disabled (XAI / global explanations):
# import json

from fastapi import FastAPI, HTTPException, status  # , BackgroundTasks, Query
# from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import joblib
import pandas as pd
import mlflow

try:
    from dotenv import load_dotenv
    if os.path.exists(".env.fd"):
        load_dotenv(".env.fd")
    elif os.path.exists(".env"):
        load_dotenv(".env")
except ImportError:
    pass

if __package__ == "backend":
    from backend.utility_files.inference_transformer import prepare_inference_input
    # Temporarily disabled (XAI & Evidently AI):
    # from backend.utility_files.explainer import DeliveryTimeExplainer, get_default_global_importance
    # from backend.utility_files.drift_detector import (
    #     log_inference_record,
    #     log_inference_records,
    #     run_drift_analysis,
    #     get_cached_or_fresh_drift_summary,
    #     get_drift_html_content,
    #     get_recent_inference_logs
    # )
else:
    from utility_files.inference_transformer import prepare_inference_input
    # Temporarily disabled (XAI & Evidently AI):
    # from utility_files.explainer import DeliveryTimeExplainer, get_default_global_importance
    # from utility_files.drift_detector import (
    #     log_inference_record,
    #     log_inference_records,
    #     run_drift_analysis,
    #     get_cached_or_fresh_drift_summary,
    #     get_drift_html_content,
    #     get_recent_inference_logs
    # )


# Configuration
REGISTERED_MODEL_NAME = "FoodDeliveryTimeModel"
PRODUCTION_ALIAS = "production"
DAGSHUB_USERNAME = "Aryanupadhyay23"
MLFLOW_TRACKING_URI = (
    "https://dagshub.com/Aryanupadhyay23/Food-Delivery-Time-prediction.mlflow"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model_pipeline = None
# explainer_engine = None


def configure_mlflow():
    dagshub_token = os.environ.get("DAGSHUB_TOKEN")
    if not dagshub_token:
        raise RuntimeError("DAGSHUB_TOKEN environment variable not set.")

    os.environ["MLFLOW_TRACKING_USERNAME"] = DAGSHUB_USERNAME
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    logger.info("MLflow configured successfully using DAGSHUB_TOKEN.")


def trim_process_memory():
    """Immediately collect cyclic garbage and trim unreleased C heap pages back to the OS."""
    collected = gc.collect()
    trimmed = False
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
            trimmed = True
    except Exception:
        pass
    logger.info(f"Memory trimmed: {collected} garbage-collected objects (malloc_trim={trimmed}).")


def load_production_model():
    global model_pipeline  # , explainer_engine
    local_model_path = Path(__file__).resolve().parent / "models" / "stacking_lgb_rf_pipeline.joblib"
    if not local_model_path.exists():
        local_model_path = Path(__file__).resolve().parent / "models" / "stacking_cat_rf_pipeline.joblib"

    dagshub_token = os.environ.get("DAGSHUB_TOKEN")
    try:
        if not dagshub_token:
            raise RuntimeError("DAGSHUB_TOKEN environment variable not set. Cannot access MLflow.")
        logger.info(f"Loading production model from MLflow Registry ('models:/{REGISTERED_MODEL_NAME}@{PRODUCTION_ALIAS}')...")
        model_uri = f"models:/{REGISTERED_MODEL_NAME}@{PRODUCTION_ALIAS}"
        model_pipeline = mlflow.pyfunc.load_model(model_uri)
        logger.info("Production model loaded successfully from MLflow Registry.")
    except Exception as err:
        if local_model_path.exists():
            logger.warning(f"MLflow model load failed ({err}). Loading from local artifact {local_model_path}")
            model_pipeline = joblib.load(local_model_path)
        else:
            raise

    # Temporarily disabled (XAI / SHAP):
    # try:
    #     explainer_engine = DeliveryTimeExplainer(model_pipeline)
    #     logger.info("SHAP DeliveryTimeExplainer initialized successfully.")
    # except Exception as exc:
    #     logger.warning(f"DeliveryTimeExplainer initialization notice: {exc}")

    trim_process_memory()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Asynchronous lifespan manager handling startup and shutdown non-blockingly."""
    # MLflow is preferred in production, but a local joblib model is a valid
    # fallback for development/offline startup.  Do not abort the application
    # before load_production_model() gets a chance to use that fallback.
    try:
        await asyncio.to_thread(configure_mlflow)
    except Exception as exc:
        logger.warning("MLflow configuration unavailable; trying local model fallback: %s", exc)
    await asyncio.to_thread(load_production_model)
    yield


app = FastAPI(
    title="Food Delivery Time Prediction API",
    description="Asynchronous decoupled backend API for predicting food delivery duration with Stacking Regressor (LightGBM + Random Forest)",
    version="2.0.0",
    lifespan=lifespan
)

# Enable CORS for decoupled frontend clients
app.add_middleware(
    CORSMiddleware,
    # Keep browser clients working by default while allowing deployments to
    # narrow the list. Wildcard origins are valid because credentials are off.
    allow_origins=[
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_model_ready():
    if model_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded or initializing. Please try again shortly."
        )


def _predict(records: list[dict]) -> list[float]:
    """Unified CPU-bound inference routine executed in worker threadpool without subprocess overhead."""
    raw_df = pd.DataFrame(records)
    clean_df = prepare_inference_input(raw_df)
    with joblib.parallel_backend("threading", n_jobs=1):
        preds = model_pipeline.predict(clean_df)
    return [round(float(p), 2) for p in preds]


# ── Health & Metadata Endpoints ───────────────────────────────────────────────

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {
        "status": "healthy",
        "service": "backend",
        "async": True,
        "model_loaded": model_pipeline is not None
    }


@app.get("/model-info", status_code=status.HTTP_200_OK)
async def model_info():
    return {
        "registered_model": REGISTERED_MODEL_NAME,
        "alias": PRODUCTION_ALIAS,
        "model_loaded": model_pipeline is not None
    }


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class DeliveryInput(BaseModel):
    # Route & Geolocation (default: Mumbai Route)
    Restaurant_latitude: float = Field(19.0760, ge=6.0, le=38.0, description="Restaurant latitude; Indian coordinates only")
    Restaurant_longitude: float = Field(72.8777, ge=68.0, le=98.0, description="Restaurant longitude; Indian coordinates only")
    Delivery_location_latitude: float = Field(19.1200, ge=6.0, le=38.0, description="Customer delivery latitude; Indian coordinates only")
    Delivery_location_longitude: float = Field(72.9000, ge=68.0, le=98.0, description="Customer delivery longitude; Indian coordinates only")

    # Delivery Partner & Fleet Profile (ge=18.0 enforces rider age >= 18)
    Delivery_person_Age: float = Field(29.0, ge=18.0, le=70.0, description="Rider age (>= 18)")
    Delivery_person_Ratings: float = Field(4.8, ge=1.0, le=5.0, description="Rider rating between 1.0 and 5.0")
    Delivery_person_ID: str = Field("GENERICRES0001", min_length=1, description="Delivery partner ID (metadata)")
    Type_of_vehicle: str = Field("motorcycle", min_length=1, description="Vehicle type: motorcycle, scooter, electric_scooter, bicycle")
    Vehicle_condition: int = Field(2, ge=0, le=3, description="Vehicle condition: 0 (poor) to 3 (excellent)")
    multiple_deliveries: float = Field(0.0, ge=0.0, le=3.0, description="Active parallel deliveries")

    # Environmental & Traffic Conditions
    Weather_conditions: str = Field("Sunny", min_length=1, description="e.g. Sunny, Cloudy, Fog, Windy, Stormy, Sandstorms")
    Road_traffic_density: str = Field("Medium", min_length=1, description="e.g. Low, Medium, High, Jam")
    Festival: str = Field("No", min_length=1, description="Festival surge: Yes or No")
    City: str = Field(
        "Metropolitian",
        min_length=1,
        description="Delivery area type: Metropolitian, Urban, or Semi-Urban; literal city name is not required"
    )

    # Order Details & Timing
    ID: str = Field("ORD_001", min_length=1, description="Order ID")
    Type_of_order: str = Field("Meal", min_length=1, description="Order category: Meal, Snack, Drinks, Buffet")
    Order_Date: str = Field(
        default_factory=lambda: datetime.now().strftime("%d-%m-%Y"),
        pattern=r"\d{2}-\d{2}-\d{4}",
        description="Date in DD-MM-YYYY format"
    )
    Time_Orderd: str = Field(
        "19:30",
        pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$",
        description="Order time in HH:MM format",
    )

    @field_validator("Order_Date")
    @classmethod
    def validate_order_date(cls, value: str) -> str:
        try:
            datetime.strptime(value, "%d-%m-%Y")
        except ValueError as exc:
            raise ValueError("Order_Date must be a real date in DD-MM-YYYY format") from exc
        return value


class BatchDeliveryInput(BaseModel):
    orders: list[DeliveryInput] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of delivery orders for batch prediction",
    )


# ── Prediction Endpoints ──────────────────────────────────────────────────────

@app.post("/predict", status_code=status.HTTP_200_OK)
async def predict_delivery_time(data: DeliveryInput):  # , background_tasks: BackgroundTasks
    """Predict without blocking the event loop."""
    _check_model_ready()
    try:
        raw_dict = data.model_dump()
        predictions = await asyncio.to_thread(_predict, [raw_dict])
        predicted_eta = predictions[0]
        # Temporarily disabled (Evidently AI inference logging):
        # background_tasks.add_task(log_inference_record, raw_dict, predicted_eta)
        return {"estimated_delivery_minutes": predicted_eta}
    except Exception as e:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Inference error: {str(e)}"
        )


@app.post("/predict/batch", status_code=status.HTTP_200_OK)
async def predict_delivery_time_batch(batch_data: BatchDeliveryInput):  # , background_tasks: BackgroundTasks
    """Predict a batch of orders without blocking the event loop."""
    _check_model_ready()
    try:
        dicts = [order.model_dump() for order in batch_data.orders]
        predictions = await asyncio.to_thread(_predict, dicts)
        # Temporarily disabled (Evidently AI inference logging):
        # background_tasks.add_task(log_inference_records, list(zip(dicts, predictions)))
        return {
            "predictions": [
                {
                    "order_id": dicts[i].get("ID", f"order_{i}"),
                    "estimated_delivery_minutes": predictions[i]
                }
                for i in range(len(predictions))
            ],
            "total_orders": len(predictions)
        }
    except Exception as e:
        logger.exception("Batch prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch inference error: {str(e)}"
        )


# ── Explainable AI (SHAP) Endpoints (Temporarily Disabled) ───────────────────
#
# @app.post("/explain", status_code=status.HTTP_200_OK)
# async def explain_delivery(data: DeliveryInput, background_tasks: BackgroundTasks):
#     """Generate SHAP without blocking the event loop; log after responding."""
#     _check_model_ready()
#     try:
#         raw_dict = data.model_dump()
#         predictions = await asyncio.to_thread(_predict, [raw_dict])
#         predicted_eta = predictions[0]
#         background_tasks.add_task(log_inference_record, raw_dict, predicted_eta)
#
#         if explainer_engine is not None:
#             explanation = await asyncio.to_thread(
#                 explainer_engine.explain_instance,
#                 pd.DataFrame([raw_dict]),
#                 predicted_eta
#             )
#         else:
#             explanation = {
#                 "predicted_time_minutes": predicted_eta,
#                 "base_value_minutes": 25.4,
#                 "net_impact_minutes": round(predicted_eta - 25.4, 1),
#                 "attributions": [],
#                 "delay_factors": [],
#                 "speedup_factors": [],
#                 "top_driver": None
#             }
#
#         return {
#             "estimated_delivery_minutes": predicted_eta,
#             "explanation": explanation
#         }
#     except Exception as e:
#         logger.exception("Explanation failed.")
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail=f"Explanation error: {str(e)}"
#         )
#
#
# @app.get("/explain/global", status_code=status.HTTP_200_OK)
# async def get_global_explanations():
#     """Return global SHAP feature importance rankings and summary statistics."""
#     report_paths = [
#         Path(__file__).resolve().parent / "reports" / "shap_global_importance.json",
#         Path(__file__).resolve().parent / "artifacts" / "global_shap_importance.json",
#     ]
#     for rpath in report_paths:
#         if rpath.exists():
#             try:
#                 with open(rpath, "r", encoding="utf-8") as f:
#                     report = json.load(f)
#                     if report.get("xai_engine") == "SHAP_PermutationExplainer_full_stacking":
#                         return report
#             except Exception:
#                 pass
#     return {
#         "status": "success",
#         "global_importance": get_default_global_importance(),
#         "model_architecture": "Stacking Regressor (LightGBM + Random Forest -> Meta Decision Tree)"
#     }
#
#
# ── Evidently AI Monitoring & Data Drift Endpoints (Temporarily Disabled) ────
#
# @app.get("/monitoring/drift-summary", status_code=status.HTTP_200_OK)
# async def monitoring_drift_summary():
#     """Returns high-level summary of dataset and feature-level data drift."""
#     try:
#         summary = await asyncio.to_thread(get_cached_or_fresh_drift_summary)
#         return summary
#     except Exception as err:
#         logger.exception("Failed to retrieve drift summary.")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Drift analysis error: {str(err)}"
#         )
#
#
# @app.get("/monitoring/drift-report-html", response_class=HTMLResponse)
# async def monitoring_drift_report_html():
#     """Serves the interactive Evidently AI Data Drift HTML dashboard."""
#     try:
#         html_content = await asyncio.to_thread(get_drift_html_content)
#         return HTMLResponse(content=html_content, status_code=status.HTTP_200_OK)
#     except Exception as err:
#         logger.exception("Failed to generate Evidently HTML report.")
#         return HTMLResponse(
#             content=f"<h3>Error loading Evidently report: {str(err)}</h3>",
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
#         )
#
#
# @app.get("/monitoring/logs", status_code=status.HTTP_200_OK)
# async def monitoring_logs(limit: int = Query(50, ge=1, le=500)):
#     """Retrieves latest production inference requests logged to local CSV."""
#     try:
#         logs = await asyncio.to_thread(get_recent_inference_logs, limit)
#         return {"total_returned": len(logs), "logs": logs}
#     except Exception as err:
#         logger.exception("Failed to read inference logs.")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Error reading inference logs: {str(err)}"
#         )
#
#
# @app.post("/monitoring/refresh-report", status_code=status.HTTP_200_OK)
# async def monitoring_refresh_report():
#     """Forces an immediate re-evaluation of data drift using Evidently AI."""
#     try:
#         summary = await asyncio.to_thread(run_drift_analysis)
#         return summary
#     except Exception as err:
#         logger.exception("Drift report refresh failed.")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Refresh error: {str(err)}"
#         )
