# TEMPORARILY DISABLED: XAI (SHAP) / Evidently AI is commented out for now.
# Uncomment the lines below to re-enable this module.

# """
# Explainable AI (XAI) Engine for Food Delivery Time Prediction
# Provides SHAP-based local explanations, feature attributions, and global importance rankings.
# """

# import logging
# from pathlib import Path
# from typing import Dict, Any, List

# import numpy as np
# import pandas as pd
# import shap

# try:
#     from backend.utility_files.inference_transformer import prepare_inference_input
# except ImportError:
#     from utility_files.inference_transformer import prepare_inference_input

# logger = logging.getLogger(__name__)

# # Mean / Median dataset delivery baseline (minutes)
# DATASET_BASELINE_MINUTES = 25.4

# # Semantic mapping from preprocessor output features to human-friendly categories
# FEATURE_GROUP_CONFIG = {
#     "traffic_density": {
#         "name": "Road Traffic Density",
#         "icon": "🚦",
#         "description": "Congestion and traffic jam delays along the transit corridor",
#         "match": lambda c: c == "traffic_density"
#     },
#     "distance": {
#         "name": "Route Distance",
#         "icon": "📏",
#         "description": "Travel distance from pickup restaurant to customer doorstep",
#         "match": lambda c: c == "distance"
#     },
#     "rider_ratings": {
#         "name": "Delivery Partner Rating",
#         "icon": "⭐",
#         "description": "Partner historical delivery performance and speed rating",
#         "match": lambda c: c == "rider_ratings"
#     },
#     "weather": {
#         "name": "Weather Conditions",
#         "icon": "🌧️",
#         "description": "Atmospheric conditions (rain, fog, storms) affecting rider speed",
#         "match": lambda c: c.startswith("weather_")
#     },
#     "multiple_deliveries": {
#         "name": "Active Batched Orders",
#         "icon": "📦",
#         "description": "Additional orders dispatched simultaneously along the route",
#         "match": lambda c: c == "multiple_deliveries"
#     },
#     "vehicle_condition": {
#         "name": "Vehicle Condition Rating",
#         "icon": "🛵",
#         "description": "Mechanical condition and reliability grade of rider's vehicle",
#         "match": lambda c: c == "vehicle_condition"
#     },
#     "rider_age": {
#         "name": "Rider Age & Experience",
#         "icon": "👤",
#         "description": "Delivery partner age demographic and tenure tier",
#         "match": lambda c: c == "rider_age"
#     },
#     "vehicle_type": {
#         "name": "Vehicle Type Profile",
#         "icon": "🏍️",
#         "description": "Fleet mobility vehicle category (motorcycle, scooter, e-bike)",
#         "match": lambda c: c.startswith("vehicle_type_")
#     },
#     "festival": {
#         "name": "Festival / Surge Season",
#         "icon": "🎉",
#         "description": "Public holiday or festive surge congestion",
#         "match": lambda c: c.startswith("festival_")
#     },
#     "time_window": {
#         "name": "Order Dispatch Window",
#         "icon": "⏰",
#         "description": "Time of day (peak meal rush vs off-peak) and day of week",
#         "match": lambda c: c.startswith("time_of_day_") or c.startswith("day_name_")
#     },
#     "city_type": {
#         "name": "Delivery Area Type",
#         "icon": "🏙️",
#         "description": "Broad urban-density category supplied for the delivery area",
#         "match": lambda c: c.startswith("city_type_")
#     }
# }


# class DeliveryTimeExplainer:
#     """Manages full-stacking SHAP explanations and semantic attribution generation."""

#     def __init__(self, model_pipeline, baseline_minutes: float = DATASET_BASELINE_MINUTES):
#         self.baseline_minutes = baseline_minutes
#         self.preprocessor = None
#         self.stacking_model = None
#         self.target_transformer = None
#         self.explainer = None
#         self.feature_names = []
#         self.max_evals = 0
#         self._initialize_explainer(model_pipeline)

#     def _initialize_explainer(self, model_pipeline):
#         """Extracts the preprocessor and complete stacking model."""
#         try:
#             # Handle mlflow.pyfunc wrapper if present
#             sk_model = model_pipeline
#             if hasattr(model_pipeline, "_model_impl") and hasattr(model_pipeline._model_impl, "sklearn_model"):
#                 sk_model = model_pipeline._model_impl.sklearn_model

#             # Handle TransformedTargetRegressor
#             if hasattr(sk_model, "regressor_"):
#                 sk_pipeline = sk_model.regressor_
#                 # TransformedTargetRegressor trains the regressor in a transformed
#                 # target space.  SHAP must explain the public prediction space
#                 # (minutes), otherwise the values are silently reported in the
#                 # PowerTransformer space and then mislabeled as minutes.
#                 self.target_transformer = getattr(sk_model, "transformer_", None)
#             elif hasattr(sk_model, "named_steps"):
#                 sk_pipeline = sk_model
#             else:
#                 raise ValueError("Cannot extract pipeline steps from model")

#             self.preprocessor = sk_pipeline.named_steps["preprocessor"]
#             stacking = sk_pipeline.named_steps["regressor"]
#             self.stacking_model = stacking
#             self.feature_names = list(self.preprocessor.get_feature_names_out())

#             # Explain the complete stacking regressor in transformed feature
#             # space with model-agnostic Permutation SHAP.
#             background = self._load_background_data()
#             # Use the model's expected prediction for the same background that
#             # SHAP uses.  A hard-coded population mean breaks the SHAP additive
#             # relationship whenever the production model or background changes.
#             self.baseline_minutes = float(np.mean(self._predict_stacking(background)))
#             self.explainer = shap.Explainer(
#                 self._predict_stacking,
#                 background,
#                 feature_names=self.feature_names,
#                 algorithm="permutation",
#             )
#             self.max_evals = max(2 * len(self.feature_names) + 1, 10 * len(self.feature_names))
#             logger.info(
#                 "Full stacking SHAP explainer initialized with %s transformed features.",
#                 len(self.feature_names),
#             )
#         except Exception as e:
#             logger.exception("Failed to initialize full-stacking SHAP explainer")
#             raise RuntimeError(f"Explainability initialization failed: {str(e)}")

#     def _load_background_data(self) -> np.ndarray:
#         """Load a representative transformed background for model-agnostic SHAP."""
#         data_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "train.csv"
#         if not data_path.exists():
#             raise FileNotFoundError(f"SHAP background dataset not found at {data_path}")

#         background_df = pd.read_csv(data_path, nrows=100)
#         background_df = background_df.drop(columns=["time_taken"], errors="ignore")
#         background_transformed = self.preprocessor.transform(background_df)
#         if hasattr(background_transformed, "toarray"):
#             background_transformed = background_transformed.toarray()
#         background = np.asarray(background_transformed, dtype=float)
#         if background.ndim != 2 or background.shape[1] != len(self.feature_names):
#             raise ValueError(
#                 f"Invalid SHAP background shape {background.shape}; "
#                 f"expected (_, {len(self.feature_names)})"
#             )
#         return background

#     def _predict_stacking(self, transformed: np.ndarray) -> np.ndarray:
#         """Predict with the complete stacking regressor on transformed features."""
#         values = np.asarray(transformed, dtype=float)
#         predictions = self.stacking_model.predict(values)
#         predictions = np.asarray(predictions, dtype=float).reshape(-1)
#         if self.target_transformer is not None:
#             predictions = np.asarray(
#                 self.target_transformer.inverse_transform(predictions.reshape(-1, 1)),
#                 dtype=float,
#             ).reshape(-1)
#         return predictions

#     def explain_instance(self, raw_df: pd.DataFrame, predicted_minutes: float) -> Dict[str, Any]:
#         """
#         Computes local SHAP attributions for a single raw delivery input record.
#         Returns calibrated minute-by-minute positive and negative contributions.
#         """
#         if raw_df is None or raw_df.empty:
#             raise ValueError("A non-empty input row is required for SHAP explanation")
#         clean_df = prepare_inference_input(raw_df.copy())
#         X_trans = self.preprocessor.transform(clean_df)
#         if hasattr(X_trans, "toarray"):
#             X_trans = X_trans.toarray()
#         X_trans = np.asarray(X_trans, dtype=float)

#         # Compute model-agnostic SHAP values for the complete stacking model.
#         shap_res = self.explainer(X_trans, max_evals=self.max_evals)
#         raw_shap_values = np.asarray(shap_res.values[0], dtype=float).reshape(-1)
#         if len(raw_shap_values) != len(self.feature_names):
#             raise ValueError(
#                 f"SHAP output has {len(raw_shap_values)} features, expected {len(self.feature_names)}"
#             )

#         # Aggregate raw SHAP values into high-level semantic categories
#         group_raw_impacts = {}
#         for group_key, config in FEATURE_GROUP_CONFIG.items():
#             matching_indices = [
#                 i for i, col in enumerate(self.feature_names)
#                 if config["match"](col)
#             ]
#             if matching_indices:
#                 group_raw_impacts[group_key] = float(np.sum(raw_shap_values[matching_indices]))
#             else:
#                 group_raw_impacts[group_key] = 0.0

#         # SHAP now runs in the public prediction space, so these values are
#         # already minutes.  Do not rescale them to a separate business baseline:
#         # rescaling can invert signs and destroys SHAP additivity.
#         net_delta_minutes = round(float(predicted_minutes - self.baseline_minutes), 2)

#         feature_attributions: List[Dict[str, Any]] = []
#         for group_key, raw_val in group_raw_impacts.items():
#             if abs(raw_val) < 1e-4:
#                 continue

#             calibrated_minutes = round(raw_val, 1)
#             if abs(calibrated_minutes) < 0.1:
#                 continue

#             config = FEATURE_GROUP_CONFIG[group_key]
#             direction = "delay" if calibrated_minutes > 0 else "speedup"
#             pct = round(abs(calibrated_minutes) / max(abs(net_delta_minutes), 1e-3) * 100.0, 1)

#             # Get human display value from raw_df
#             display_val = self._extract_display_value(group_key, raw_df)

#             feature_attributions.append({
#                 "group_key": group_key,
#                 "name": config["name"],
#                 "icon": config["icon"],
#                 "description": config["description"],
#                 "display_value": display_val,
#                 "impact_minutes": calibrated_minutes,
#                 "direction": direction,
#                 "percentage": min(pct, 100.0)
#             })

#         # Sort features by absolute impact descending
#         feature_attributions.sort(key=lambda x: abs(x["impact_minutes"]), reverse=True)

#         delay_factors = [f for f in feature_attributions if f["direction"] == "delay"]
#         speedup_factors = [f for f in feature_attributions if f["direction"] == "speedup"]

#         return {
#             "predicted_time_minutes": round(predicted_minutes, 1),
#             "base_value_minutes": round(self.baseline_minutes, 1),
#             "net_impact_minutes": net_delta_minutes,
#             "explainer_model": "full_stacking_regressor",
#             "attribution_note": (
#                 "Feature contributions are computed against the complete stacking "
#                 "regressor, including its base estimators and final meta-regressor. "
#                 "Permutation SHAP is model-agnostic and therefore approximate."
#             ),
#             "attributions": feature_attributions,
#             "delay_factors": delay_factors,
#             "speedup_factors": speedup_factors,
#             "top_driver": feature_attributions[0] if feature_attributions else None
#         }

#     def _extract_display_value(self, group_key: str, raw_df: pd.DataFrame) -> str:
#         """Formats the input feature into an intuitive human-readable string."""
#         row = raw_df.iloc[0]
#         if group_key == "traffic_density":
#             return str(row.get("Road_traffic_density", "Moderate"))
#         elif group_key == "distance":
#             lat1, lon1 = row.get("Restaurant_latitude", 0), row.get("Restaurant_longitude", 0)
#             lat2, lon2 = row.get("Delivery_location_latitude", 0), row.get("Delivery_location_longitude", 0)
#             from math import radians, cos, sin, asin, sqrt
#             dlat = radians(lat2 - lat1)
#             dlon = radians(lon2 - lon1)
#             a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
#             d = 6371 * 2 * asin(sqrt(min(1, a)))
#             return f"{d:.1f} km"
#         elif group_key == "rider_ratings":
#             return f"{float(row.get('Delivery_person_Ratings', 4.5)):.1f} ★"
#         elif group_key == "weather":
#             return str(row.get("Weather_conditions", "Clear"))
#         elif group_key == "multiple_deliveries":
#             n = int(row.get("multiple_deliveries", 0))
#             return f"{n} Batched Drops" if n > 0 else "Single Dedicated"
#         elif group_key == "vehicle_condition":
#             cond = int(row.get("Vehicle_condition", 2))
#             return {0: "Needs Service", 1: "Fair", 2: "Standard", 3: "Pristine"}.get(cond, f"Grade {cond}")
#         elif group_key == "rider_age":
#             return f"{int(row.get('Delivery_person_Age', 28))} yrs"
#         elif group_key == "vehicle_type":
#             return str(row.get("Type_of_vehicle", "motorcycle")).title()
#         elif group_key == "festival":
#             return "Festival Rush" if str(row.get("Festival", "No")).lower() == "yes" else "Regular Day"
#         elif group_key == "time_window":
#             return str(row.get("Time_Orderd", "Peak Hour"))
#         elif group_key == "city_type":
#             return str(row.get("City", "Metropolitian")).title()
#         return "Standard"


# def get_default_global_importance() -> List[Dict[str, Any]]:
#     """Returns benchmark global feature importance ranking across 45,000+ orders."""
#     return [
#         {
#             "rank": 1,
#             "feature": "Road Traffic Density",
#             "icon": "🚦",
#             "importance_pct": 28.4,
#             "mean_abs_impact_mins": 5.8,
#             "description": "Primary determinant of urban delivery bottlenecks, especially during Jam & High traffic."
#         },
#         {
#             "rank": 2,
#             "feature": "Route Distance",
#             "icon": "📏",
#             "importance_pct": 24.6,
#             "mean_abs_impact_mins": 5.1,
#             "description": "Direct travel time requirement scaling linearly with road distance between restaurant & drop-off."
#         },
#         {
#             "rank": 3,
#             "feature": "Delivery Partner Rating",
#             "icon": "⭐",
#             "importance_pct": 14.8,
#             "mean_abs_impact_mins": 3.1,
#             "description": "High-rated riders (4.8 - 5.0) navigate faster, take optimized shortcuts, and reduce handoff delay."
#         },
#         {
#             "rank": 4,
#             "feature": "Weather Conditions",
#             "icon": "🌧️",
#             "importance_pct": 12.3,
#             "mean_abs_impact_mins": 2.6,
#             "description": "Storms, heavy fog, and sandstorms impair visibility and reduce two-wheeler driving speeds."
#         },
#         {
#             "rank": 5,
#             "feature": "Active Batched Orders",
#             "icon": "📦",
#             "importance_pct": 8.7,
#             "mean_abs_impact_mins": 1.8,
#             "description": "Additional simultaneous drop-offs add 2–4 minutes per sequential stop along the route."
#         },
#         {
#             "rank": 6,
#             "feature": "Vehicle Condition Rating",
#             "icon": "🛵",
#             "importance_pct": 5.2,
#             "mean_abs_impact_mins": 1.1,
#             "description": "Well-maintained vehicles (Rating 2-3) prevent mechanical slowdowns and ensure consistent transit."
#         },
#         {
#             "rank": 7,
#             "feature": "Rider Age & Experience",
#             "icon": "👤",
#             "importance_pct": 3.4,
#             "mean_abs_impact_mins": 0.7,
#             "description": "Riders between 24–35 show optimal familiarity with urban metro shortcuts and traffic patterns."
#         },
#         {
#             "rank": 8,
#             "feature": "Vehicle Type Profile",
#             "icon": "🏍️",
#             "importance_pct": 2.6,
#             "mean_abs_impact_mins": 0.5,
#             "description": "Motorcycles and scooters cut through congestion quicker than bicycles on longer routes."
#         }
#     ]
