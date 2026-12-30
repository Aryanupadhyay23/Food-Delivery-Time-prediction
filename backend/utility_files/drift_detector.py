# TEMPORARILY DISABLED: XAI (SHAP) / Evidently AI is commented out for now.
# Uncomment the lines below to re-enable this module.

# """
# Evidently AI Data Drift Detection & Local Inference Logging Engine
# Logs live inference requests to a local CSV file, detects covariate and prediction drift
# against baseline training distributions, and generates interactive Evidently HTML reports.
# """

# import os
# import json
# import logging
# import tempfile
# import threading
# from datetime import datetime
# from pathlib import Path
# from typing import Dict, Any, List, Optional, Tuple

# if "MPLCONFIGDIR" not in os.environ:
#     _mpl_dir = os.path.join(tempfile.gettempdir(), "matplotlib_drift_cache")
#     os.makedirs(_mpl_dir, exist_ok=True)
#     os.environ["MPLCONFIGDIR"] = _mpl_dir

# import numpy as np
# import pandas as pd

# try:
#     # Evidently 0.7+ returns a Snapshot from Report.run().  Keeping the import
#     # fallback makes the service usable with older pinned deployments too.
#     from evidently import Report
#     from evidently.presets import DataDriftPreset
#     _EVIDENTLY_MODERN = True
# except ImportError:
#     from evidently.legacy.report import Report
#     from evidently.legacy.metric_preset import DataDriftPreset
#     _EVIDENTLY_MODERN = False

# try:
#     from backend.utility_files.inference_transformer import prepare_inference_input
# except ImportError:
#     from utility_files.inference_transformer import prepare_inference_input

# logger = logging.getLogger(__name__)

# # File paths
# BASE_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = BASE_DIR / "data"
# REPORTS_DIR = BASE_DIR / "reports"
# PROCESSED_DATA_PATH = DATA_DIR / "processed" / "train.csv"
# LOGS_FILE_PATH = DATA_DIR / "production_inference_logs.csv"
# REPORT_HTML_PATH = REPORTS_DIR / "evidently_drift_report.html"
# REPORT_JSON_PATH = REPORTS_DIR / "evidently_drift_metrics.json"
# CACHE_MAX_AGE_SECONDS = 15 * 60
# MONITORING_SCHEMA_VERSION = "input_features_only_v1"

# # Thread lock for concurrent CSV writes
# _csv_lock = threading.Lock()

# # Target columns to monitor for data drift
# MONITORED_FEATURES = [
#     "rider_age",
#     "rider_ratings",
#     "weather",
#     "traffic_density",
#     "vehicle_condition",
#     "order_type",
#     "vehicle_type",
#     "multiple_deliveries",
#     "festival",
#     "city_type",
#     "distance"
# ]

# FEATURE_METADATA = {
#     "rider_age": {"name": "Rider Age", "type": "Numerical", "icon": "👤"},
#     "rider_ratings": {"name": "Rider Rating", "type": "Numerical", "icon": "⭐"},
#     "weather": {"name": "Weather Condition", "type": "Categorical", "icon": "🌧️"},
#     "traffic_density": {"name": "Traffic Density", "type": "Categorical", "icon": "🚦"},
#     "vehicle_condition": {"name": "Vehicle Condition", "type": "Numerical", "icon": "🛵"},
#     "order_type": {"name": "Order Category", "type": "Categorical", "icon": "🍔"},
#     "vehicle_type": {"name": "Vehicle Mobility", "type": "Categorical", "icon": "🏍️"},
#     "multiple_deliveries": {"name": "Batched Deliveries", "type": "Numerical", "icon": "📦"},
#     "festival": {"name": "Festival Surge", "type": "Categorical", "icon": "🎉"},
#     "city_type": {"name": "Delivery Area Type", "type": "Categorical", "icon": "🏙️"},
#     "distance": {"name": "Trip Distance (km)", "type": "Numerical", "icon": "📏"}
# }


# def ensure_directories():
#     DATA_DIR.mkdir(parents=True, exist_ok=True)
#     REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# def ensure_production_log_file():
#     """Create only an empty production log; rows must come from real predictions."""
#     ensure_directories()
#     if LOGS_FILE_PATH.exists() and os.path.getsize(LOGS_FILE_PATH) > 0:
#         return
#     columns = [
#         "timestamp",
#         "order_id",
#         "rider_age",
#         "rider_ratings",
#         "weather",
#         "traffic_density",
#         "vehicle_condition",
#         "order_type",
#         "vehicle_type",
#         "multiple_deliveries",
#         "festival",
#         "city_type",
#         "day_name",
#         "time_of_day",
#         "distance",
#         "estimated_delivery_minutes",
#     ]
#     header_df = pd.DataFrame(columns=columns)
#     with _csv_lock:
#         header_df.to_csv(LOGS_FILE_PATH, index=False)


# def _safe_float(val: Any, default: float = 0.0) -> float:
#     try:
#         if val is None or pd.isna(val):
#             return default
#         return float(val)
#     except (ValueError, TypeError):
#         return default


# def _safe_int(val: Any, default: int = 0) -> int:
#     try:
#         if val is None or pd.isna(val):
#             return default
#         return int(float(val))
#     except (ValueError, TypeError):
#         return default


# def _safe_str(val: Any, default: str = "unknown") -> str:
#     if val is None or pd.isna(val):
#         return default
#     s = str(val).strip()
#     return s if s else default


# def _format_log_row(raw_record: Dict[str, Any], clean_series: pd.Series, predicted_eta: float) -> Dict[str, Any]:
#     """Safely extracts all monitored and metadata features from either transformed or raw records."""
#     order_id = raw_record.get("ID") or raw_record.get("order_id") or f"ORD_{int(datetime.now().timestamp())}"

#     def get_val(clean_key: str, raw_keys: List[str], fallback: Any) -> Any:
#         if clean_key in clean_series and not pd.isna(clean_series[clean_key]):
#             return clean_series[clean_key]
#         for rk in raw_keys:
#             if rk in raw_record and not pd.isna(raw_record[rk]):
#                 return raw_record[rk]
#         return fallback

#     rider_age = _safe_float(get_val("rider_age", ["Delivery_person_Age", "rider_age"], 28.0), 28.0)
#     rider_ratings = _safe_float(get_val("rider_ratings", ["Delivery_person_Ratings", "rider_ratings"], 4.8), 4.8)
#     weather = _safe_str(get_val("weather", ["Weather_conditions", "weather"], "sunny")).lower()
#     traffic_density = _safe_str(get_val("traffic_density", ["Road_traffic_density", "traffic_density"], "medium")).lower()
#     vehicle_condition = _safe_int(get_val("vehicle_condition", ["Vehicle_condition", "vehicle_condition"], 2), 2)
#     order_type = _safe_str(get_val("order_type", ["Type_of_order", "order_type"], "meal")).lower()
#     vehicle_type = _safe_str(get_val("vehicle_type", ["Type_of_vehicle", "vehicle_type"], "motorcycle")).lower()
#     multiple_deliveries = _safe_float(get_val("multiple_deliveries", ["multiple_deliveries"], 0.0), 0.0)
#     festival = _safe_str(get_val("festival", ["Festival", "festival"], "no")).lower()
#     city_type = _safe_str(get_val("city_type", ["City", "city_type"], "metropolitian")).lower()
#     day_name = _safe_str(get_val("day_name", ["day_name"], datetime.now().strftime("%A"))).lower()
#     time_of_day = _safe_str(get_val("time_of_day", ["time_of_day"], "dinner_peak")).lower()
#     distance = round(_safe_float(get_val("distance", ["distance"], 5.0), 5.0), 2)
#     eta = round(_safe_float(predicted_eta, 25.0), 2)

#     return {
#         "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "order_id": str(order_id),
#         "rider_age": rider_age,
#         "rider_ratings": rider_ratings,
#         "weather": weather,
#         "traffic_density": traffic_density,
#         "vehicle_condition": vehicle_condition,
#         "order_type": order_type,
#         "vehicle_type": vehicle_type,
#         "multiple_deliveries": multiple_deliveries,
#         "festival": festival,
#         "city_type": city_type,
#         "day_name": day_name,
#         "time_of_day": time_of_day,
#         "distance": distance,
#         "estimated_delivery_minutes": eta
#     }


# def log_inference_records(records: List[Tuple[Dict[str, Any], float]]):
#     """
#     Appends multiple incoming inference requests and their model predictions into the local CSV log.
#     Executes in a single atomic file append with thread safety.
#     """
#     if not records:
#         return
#     ensure_directories()
#     try:
#         raw_records = [r[0] for r in records]
#         raw_df = pd.DataFrame(raw_records)
#         try:
#             clean_df = prepare_inference_input(raw_df.copy())
#         except Exception as prep_err:
#             logger.warning(f"Inference preparation during logging notice: {prep_err}. Falling back to direct extraction.")
#             clean_df = pd.DataFrame()

#         rows = []
#         for i, (raw_record, eta) in enumerate(records):
#             clean_s = clean_df.iloc[i] if (not clean_df.empty and i < len(clean_df)) else pd.Series(dtype=object)
#             rows.append(_format_log_row(raw_record, clean_s, eta))

#         batch_df = pd.DataFrame(rows)
#         with _csv_lock:
#             file_exists = LOGS_FILE_PATH.exists() and os.path.getsize(LOGS_FILE_PATH) > 0
#             batch_df.to_csv(LOGS_FILE_PATH, mode="a", header=not file_exists, index=False)
#         logger.info(f"Logged {len(batch_df)} inference record(s) to {LOGS_FILE_PATH}")
#     except Exception as exc:
#         logger.error(f"Failed to log inference records to CSV: {exc}", exc_info=True)


# def log_inference_record(raw_record: Dict[str, Any], predicted_eta: float):
#     """
#     Appends an incoming inference request and its model prediction into the local CSV log.
#     Converts raw API parameters into standardized schema matching the reference baseline.
#     """
#     log_inference_records([(raw_record, predicted_eta)])


# def load_reference_dataset(sample_size: int = 500) -> pd.DataFrame:
#     """Loads a representative sample from baseline training data."""
#     if not PROCESSED_DATA_PATH.exists():
#         raise FileNotFoundError(f"Processed training reference not found at {PROCESSED_DATA_PATH}")

#     df_ref = pd.read_csv(PROCESSED_DATA_PATH, nrows=sample_size)
#     if "time_taken" in df_ref.columns:
#         df_ref["estimated_delivery_minutes"] = df_ref["time_taken"].astype(float)
#     return df_ref


# def load_current_dataset(limit: Optional[int] = None) -> pd.DataFrame:
#     """Loads production inference logs from local CSV.

#     By default, all logged production predictions are evaluated. A limit is
#     retained only for explicitly bounded diagnostic calls.
#     """
#     with _csv_lock:
#         df_cur = pd.read_csv(LOGS_FILE_PATH)
#     if limit is not None and len(df_cur) > limit:
#         df_cur = df_cur.tail(limit)
#     return df_cur


# def run_drift_analysis(ref_sample_size: int = 400, cur_limit: Optional[int] = None) -> Dict[str, Any]:
#     """
#     Executes Evidently AI data drift detection comparing baseline vs production logs.
#     Saves HTML report and JSON metrics locally, returning structured summary.
#     """
#     ensure_directories()
#     ensure_production_log_file()

#     df_ref = load_reference_dataset(sample_size=ref_sample_size)
#     df_cur = load_current_dataset(limit=cur_limit)

#     # Subset common monitored features
#     common_cols = [c for c in MONITORED_FEATURES if c in df_ref.columns and c in df_cur.columns]
#     ref_subset = df_ref[common_cols].dropna().copy()
#     cur_subset = df_cur[common_cols].dropna().copy()

#     # Build and run Evidently Report
#     if not common_cols:
#         raise ValueError("Reference and current datasets must contain monitored rows and columns")
#     if ref_subset.empty:
#         raise ValueError("Reference dataset must contain monitored rows")
#     if cur_subset.empty:
#         # Never leave a previous report available after the monitored stream
#         # has been reset; that would display stale drift results as current.
#         if REPORT_HTML_PATH.exists():
#             try:
#                 REPORT_HTML_PATH.unlink()
#             except OSError:
#                 logger.warning("Could not remove stale Evidently HTML report")
#         return {
#             "status": "no_data",
#             "message": "No real production predictions have been logged yet.",
#             "dataset_drift": False,
#             "drift_share": 0.0,
#             "drift_share_pct": 0.0,
#             "number_of_drifted_features": 0,
#             "total_monitored_features": len(common_cols),
#             "current_sample_size": 0,
#             "reference_sample_size": len(ref_subset),
#             "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#             "features": [],
#             "report_html_available": False,
#             "schema_version": MONITORING_SCHEMA_VERSION,
#         }

#     report = Report(metrics=[DataDriftPreset(columns=common_cols)])
#     result_snapshot = report.run(current_data=cur_subset, reference_data=ref_subset)

#     # Save HTML report
#     try:
#         if _EVIDENTLY_MODERN:
#             result_snapshot.save_html(str(REPORT_HTML_PATH))
#         else:
#             report.save_html(str(REPORT_HTML_PATH))
#     except Exception as err:
#         logger.warning(f"Could not save Evidently HTML report: {err}")

#     # Extract metrics dictionary
#     if _EVIDENTLY_MODERN:
#         metrics_list = result_snapshot.dict().get("metrics", [])
#     else:
#         metrics_list = result_snapshot.as_dict().get("metrics", [])

#     dataset_drift = False
#     drift_share = 0.0
#     num_drifted_cols = 0
#     total_cols = len(common_cols)
#     columns_drift_dict = {}

#     for metric in metrics_list:
#         res = metric.get("result", {})
#         if "dataset_drift" in res:
#             dataset_drift = bool(res.get("dataset_drift", False))
#         if "drift_share" in res and res.get("drift_share") is not None:
#             drift_share = float(res.get("drift_share", 0.0))
#         if "number_of_drifted_columns" in res:
#             num_drifted_cols = int(res.get("number_of_drifted_columns", 0))
#         if "number_of_columns" in res:
#             total_cols = int(res.get("number_of_columns", total_cols))
#         if "drift_by_columns" in res and res.get("drift_by_columns"):
#             columns_drift_dict = res.get("drift_by_columns", {})

#         # Evidently 0.7 emits one DriftedColumnsCount result and one ValueDrift
#         # result per column instead of the legacy DataDriftTable structure.
#         if _EVIDENTLY_MODERN:
#             metric_name = str(metric.get("metric_name", ""))
#             value = metric.get("value")
#             if "DriftedColumnsCount" in metric_name and isinstance(value, dict):
#                 num_drifted_cols = int(value.get("count", 0))
#                 drift_share = float(value.get("share", 0.0))
#                 total_cols = len(common_cols)
#                 dataset_drift = drift_share >= 0.5
#             elif "ValueDrift" in metric_name:
#                 config = metric.get("config") or {}
#                 col = config.get("column")
#                 if col in common_cols:
#                     score = float(value) if value is not None else 1.0
#                     threshold = float(config.get("threshold") or 0.05)
#                     columns_drift_dict[col] = {
#                         "drift_detected": score < threshold,
#                         "drift_score": score,
#                         "stattest_name": str(config.get("method") or "automatic"),
#                         "threshold": threshold,
#                     }

#     # Format column breakdown for frontend rendering
#     drift_by_columns_list: List[Dict[str, Any]] = []
#     for col in common_cols:
#         info = columns_drift_dict.get(col, {})
#         meta = FEATURE_METADATA.get(col, {"name": col.replace("_", " ").title(), "type": "Unknown", "icon": "📊"})
#         drift_by_columns_list.append({
#             "column_name": col,
#             "display_name": meta["name"],
#             "icon": meta["icon"],
#             "feature_type": meta["type"],
#             "drift_detected": bool(info.get("drift_detected", False)),
#             "drift_score": round(float(info.get("drift_score", 1.0)), 4),
#             "stattest_name": str(info.get("stattest_name", "K-S / Chi-Square")),
#             "threshold": float(info.get("threshold", 0.05))
#         })

#     # Sort columns by drift detected first, then lowest drift score
#     drift_by_columns_list.sort(key=lambda x: (not x["drift_detected"], x["drift_score"]))

#     summary = {
#         "status": "success",
#         "schema_version": MONITORING_SCHEMA_VERSION,
#         "dataset_drift": dataset_drift,
#         "drift_share": round(drift_share, 3),
#         "drift_share_pct": round(drift_share * 100.0, 1),
#         "number_of_drifted_features": num_drifted_cols,
#         "total_monitored_features": total_cols,
#         "current_sample_size": len(cur_subset),
#         "reference_sample_size": len(ref_subset),
#         "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "features": drift_by_columns_list,
#         "report_html_available": REPORT_HTML_PATH.exists()
#     }

#     # Save summary JSON
#     try:
#         with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
#             json.dump(summary, f, indent=2)
#     except Exception as exc:
#         logger.warning(f"Could not save JSON drift summary: {exc}")

#     return summary


# def get_cached_or_fresh_drift_summary() -> Dict[str, Any]:
#     """Returns cached summary if recent, otherwise runs fresh analysis."""
#     if REPORT_JSON_PATH.exists():
#         try:
#             ensure_production_log_file()
#             with _csv_lock:
#                 with open(LOGS_FILE_PATH, "r", encoding="utf-8") as log_file:
#                     current_rows = max(0, sum(1 for _ in log_file) - 1)
#             age_seconds = datetime.now().timestamp() - REPORT_JSON_PATH.stat().st_mtime
#             if age_seconds > CACHE_MAX_AGE_SECONDS:
#                 return run_drift_analysis()
#             with open(REPORT_JSON_PATH, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#                 if (
#                     data.get("status") in {"success", "no_data"}
#                     and data.get("schema_version") == MONITORING_SCHEMA_VERSION
#                     and int(data.get("current_sample_size", -1)) == current_rows
#                     and isinstance(data.get("features"), list)
#                 ):
#                     return data
#         except Exception:
#             pass
#     return run_drift_analysis()


# def get_drift_html_content() -> str:
#     """Reads the generated Evidently HTML report as string."""
#     if not REPORT_HTML_PATH.exists():
#         run_drift_analysis()
#     if REPORT_HTML_PATH.exists():
#         with open(REPORT_HTML_PATH, "r", encoding="utf-8") as f:
#             return f.read()
#     return "<html><body><h3>Evidently report not found. Please click 'Refresh Report'.</h3></body></html>"


# def get_recent_inference_logs(limit: int = 50) -> List[Dict[str, Any]]:
#     """Returns the most recent logged inference records from local CSV."""
#     ensure_production_log_file()
#     try:
#         with _csv_lock:
#             df = pd.read_csv(LOGS_FILE_PATH)
#         recent_df = df.tail(limit).iloc[::-1]  # reverse to show newest first
#         # Replace NaN with standard None/empty for clean JSON serialization
#         recent_df = recent_df.replace({np.nan: None})
#         return recent_df.to_dict(orient="records")
#     except Exception as exc:
#         logger.error(f"Error reading inference logs: {exc}")
#         return []


# def simulate_drift_scenario(scenario_type: str, count: int = 35) -> Dict[str, Any]:
#     """
#     Injects synthetic realistic shifted production requests to test drift detection in action.
#     """
#     ensure_directories()
#     ensure_production_log_file()

#     now = datetime.now()
#     records = []

#     if scenario_type == "monsoon_flood":
#         # Severe weather drift: storms, high traffic jams, extended delivery durations
#         for i in range(count):
#             records.append({
#                 "timestamp": (now - pd.Timedelta(minutes=int(i * 3))).strftime("%Y-%m-%d %H:%M:%S"),
#                 "order_id": f"ORD_SIM_STORM_{i:03d}",
#                 "rider_age": round(float(np.random.uniform(22, 38)), 1),
#                 "rider_ratings": round(float(np.random.uniform(3.0, 4.3)), 1),
#                 "weather": "stormy",
#                 "traffic_density": "jam",
#                 "vehicle_condition": int(np.random.choice([0, 1])),
#                 "order_type": str(np.random.choice(["meal", "snack"])),
#                 "vehicle_type": "motorcycle",
#                 "multiple_deliveries": float(np.random.choice([1.0, 2.0, 3.0])),
#                 "festival": "no",
#                 "city_type": "metropolitian",
#                 "day_name": "saturday",
#                 "time_of_day": "dinner_peak",
#                 "distance": round(float(np.random.uniform(8.0, 22.0)), 2),
#                 "estimated_delivery_minutes": round(float(np.random.uniform(42.0, 58.0)), 1)
#             })

#     elif scenario_type == "festival_surge":
#         # Festival surge: Festival = yes, high multiple deliveries, metropolitan night deliveries
#         for i in range(count):
#             records.append({
#                 "timestamp": (now - pd.Timedelta(minutes=int(i * 3))).strftime("%Y-%m-%d %H:%M:%S"),
#                 "order_id": f"ORD_SIM_FEST_{i:03d}",
#                 "rider_age": round(float(np.random.uniform(20, 35)), 1),
#                 "rider_ratings": round(float(np.random.uniform(4.2, 4.9)), 1),
#                 "weather": "sunny",
#                 "traffic_density": "jam",
#                 "vehicle_condition": int(np.random.choice([1, 2, 3])),
#                 "order_type": "meal",
#                 "vehicle_type": "motorcycle",
#                 "multiple_deliveries": float(np.random.choice([2.0, 3.0])),
#                 "festival": "yes",
#                 "city_type": "metropolitian",
#                 "day_name": "sunday",
#                 "time_of_day": "dinner_peak",
#                 "distance": round(float(np.random.uniform(6.0, 16.0)), 2),
#                 "estimated_delivery_minutes": round(float(np.random.uniform(38.0, 52.0)), 1)
#             })

#     elif scenario_type == "ev_fleet_shift":
#         # Fleet mobility transition: All electric scooters, pristine vehicles, younger riders
#         for i in range(count):
#             records.append({
#                 "timestamp": (now - pd.Timedelta(minutes=int(i * 3))).strftime("%Y-%m-%d %H:%M:%S"),
#                 "order_id": f"ORD_SIM_EV_{i:03d}",
#                 "rider_age": round(float(np.random.uniform(18, 24)), 1),
#                 "rider_ratings": round(float(np.random.uniform(4.6, 5.0)), 1),
#                 "weather": "sunny",
#                 "traffic_density": "low",
#                 "vehicle_condition": 3,
#                 "order_type": "snack",
#                 "vehicle_type": "electric_scooter",
#                 "multiple_deliveries": 0.0,
#                 "festival": "no",
#                 "city_type": "urban",
#                 "day_name": "tuesday",
#                 "time_of_day": "lunch_peak",
#                 "distance": round(float(np.random.uniform(2.0, 7.0)), 2),
#                 "estimated_delivery_minutes": round(float(np.random.uniform(14.0, 22.0)), 1)
#             })

#     elif scenario_type == "reset_baseline":
#         # Reset local logs back to reference baseline
#         if LOGS_FILE_PATH.exists():
#             with _csv_lock:
#                 os.remove(LOGS_FILE_PATH)
#         ensure_production_log_file()
#         summary = run_drift_analysis()
#         return {
#             "status": "success",
#             "message": "Production inference logs reset to clean baseline distribution.",
#             "injected_count": 0,
#             "drift_summary": summary
#         }

#     else:
#         raise ValueError(f"Unknown drift scenario: {scenario_type}")

#     sim_df = pd.DataFrame(records)
#     with _csv_lock:
#         sim_df.to_csv(LOGS_FILE_PATH, mode="a", header=False, index=False)

#     logger.info(f"Injected {len(records)} simulated records for scenario '{scenario_type}'. Running drift analysis...")
#     summary = run_drift_analysis()
#     return {
#         "status": "success",
#         "scenario": scenario_type,
#         "message": f"Injected {len(records)} simulated production records under '{scenario_type}' scenario.",
#         "injected_count": len(records),
#         "drift_summary": summary
#     }
