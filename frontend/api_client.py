"""
HTTP API Client for FastAPI Prediction Service
"""

from typing import Dict, Any, Tuple, Optional
import requests

try:
    from frontend.config import BACKEND_URL
except ImportError:
    from config import BACKEND_URL


class DeliveryPredictionClient:
    """Encapsulates HTTP requests and error handling for the inference backend."""

    def __init__(self, base_url: str = BACKEND_URL):
        self.base_url = base_url

    def predict_delivery_time(
        self,
        payload: Dict[str, Any],
        timeout_seconds: int = 10
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """
        Sends prediction payload to the FastAPI backend service.
        Returns:
            (success: bool, response_dict: Optional[dict], error_message: str)
        """
        url = f"{self.base_url}/predict"
        try:
            response = requests.post(url, json=payload, timeout=timeout_seconds)
            if response.status_code == 200:
                return True, response.json(), ""
            else:
                return False, None, f"Prediction service error (HTTP {response.status_code}): {response.text}"
        except requests.exceptions.ConnectionError:
            return False, None, "Delivery Prediction Service Offline. Please verify that the backend API is running on port 8080."
        except requests.exceptions.Timeout:
            return False, None, "Prediction request timed out after 10 seconds. The server might be overloaded."
        except Exception as exc:
            return False, None, f"Unexpected error during prediction request: {str(exc)}"

    # Temporarily disabled (XAI / SHAP & Evidently AI endpoints):
    # def explain_delivery_time(
    #     self,
    #     payload: Dict[str, Any],
    #     timeout_seconds: int = 15
    # ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    #     """
    #     Sends payload to the /explain endpoint for prediction and SHAP factor attribution.
    #     Returns:
    #         (success: bool, response_dict: Optional[dict], error_message: str)
    #     """
    #     url = f"{self.base_url}/explain"
    #     try:
    #         response = requests.post(url, json=payload, timeout=timeout_seconds)
    #         if response.status_code == 200:
    #             return True, response.json(), ""
    #         else:
    #             return False, None, f"Explanation service error (HTTP {response.status_code}): {response.text}"
    #     except requests.exceptions.ConnectionError:
    #         return False, None, "Delivery Prediction Service Offline. Please verify that the backend API is running on port 8080."
    #     except requests.exceptions.Timeout:
    #         return False, None, "Explanation request timed out after 15 seconds."
    #     except Exception as exc:
    #         return False, None, f"Unexpected error during explanation request: {str(exc)}"
    #
    # def get_global_explanation(
    #     self,
    #     timeout_seconds: int = 5
    # ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    #     """
    #     Fetches global model feature importance rankings and summary statistics.
    #     """
    #     url = f"{self.base_url}/explain/global"
    #     try:
    #         response = requests.get(url, timeout=timeout_seconds)
    #         if response.status_code == 200:
    #             return True, response.json(), ""
    #         else:
    #             return False, None, f"Global explanation service error (HTTP {response.status_code}): {response.text}"
    #     except requests.exceptions.ConnectionError:
    #         return False, None, "Delivery Prediction Service Offline."
    #     except Exception as exc:
    #         return False, None, f"Unexpected error fetching global explanations: {str(exc)}"
    #
    # def get_drift_summary(
    #     self,
    #     timeout_seconds: int = 15
    # ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    #     """Fetches the high-level Evidently AI data drift summary."""
    #     url = f"{self.base_url}/monitoring/drift-summary"
    #     try:
    #         response = requests.get(url, timeout=timeout_seconds)
    #         if response.status_code == 200:
    #             return True, response.json(), ""
    #         else:
    #             return False, None, f"Drift summary error (HTTP {response.status_code}): {response.text}"
    #     except requests.exceptions.ConnectionError:
    #         return False, None, "Backend service is offline. Please check that FastAPI is running."
    #     except Exception as exc:
    #         return False, None, f"Failed to retrieve drift summary: {str(exc)}"
    #
    # def get_drift_html(
    #     self,
    #     timeout_seconds: int = 15
    # ) -> Tuple[bool, Optional[str], str]:
    #     """Fetches the interactive Evidently AI HTML report."""
    #     url = f"{self.base_url}/monitoring/drift-report-html"
    #     try:
    #         response = requests.get(url, timeout=timeout_seconds)
    #         if response.status_code == 200:
    #             return True, response.text, ""
    #         else:
    #             return False, None, f"HTML report error (HTTP {response.status_code}): {response.text}"
    #     except Exception as exc:
    #         return False, None, f"Failed to fetch HTML report: {str(exc)}"
    #
    # def get_inference_logs(
    #     self,
    #     limit: int = 50,
    #     timeout_seconds: int = 10
    # ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    #     """Fetches the latest logged production inference records."""
    #     url = f"{self.base_url}/monitoring/logs?limit={limit}"
    #     try:
    #         response = requests.get(url, timeout=timeout_seconds)
    #         if response.status_code == 200:
    #             return True, response.json(), ""
    #         else:
    #             return False, None, f"Log fetch error (HTTP {response.status_code}): {response.text}"
    #     except Exception as exc:
    #         return False, None, f"Failed to fetch inference logs: {str(exc)}"
    #
    #
    # def refresh_drift_report(
    #     self,
    #     timeout_seconds: int = 30
    # ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    #     """Triggers fresh calculation of Evidently drift report."""
    #     url = f"{self.base_url}/monitoring/refresh-report"
    #     try:
    #         response = requests.post(url, timeout=timeout_seconds)
    #         if response.status_code == 200:
    #             return True, response.json(), ""
    #         else:
    #             return False, None, f"Report refresh error (HTTP {response.status_code}): {response.text}"
    #     except Exception as exc:
    #         return False, None, f"Failed to refresh drift report: {str(exc)}"
