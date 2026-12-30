import sys
from pathlib import Path
from datetime import datetime
import streamlit as st

# Add current frontend directory to sys.path so imports work seamlessly in any environment
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config import PAGE_CONFIG, BACKEND_URL
from styles import DesignSystem
from utils import GeoMathUtility
from api_client import DeliveryPredictionClient
from state import SessionStateManager
from components import UIComponents


st.set_page_config(**PAGE_CONFIG)


def main():
    """Main application lifecycle controller."""
    # 1. Initialize State & Theme
    SessionStateManager.initialize()
    DesignSystem.inject()

    # 2. Render Header Hero
    UIComponents.render_hero_banner()

    # 3. Navigation Tabs (XAI & Evidently AI temporarily disabled)
    # tab_predict, tab_xai, tab_monitoring = st.tabs([
    #     "🚀 Live Delivery Prediction",
    #     "🔍 Explainable AI (XAI)",
    #     "🛡️ Evidently AI (Data Drift)"
    # ])

    with st.container():  # was: with tab_predict:
        # Form Composition
        with st.form("prediction_form"):
            st.markdown("##### 🌆 Step 1: Delivery Area Context")
            city_type = st.selectbox(
                "Delivery Area Type",
                options=["Metropolitian", "Urban", "Semi-Urban"],
                format_func=lambda value: {
                    "Metropolitian": "Metropolitan / Dense Urban",
                    "Urban": "Urban",
                    "Semi-Urban": "Semi-Urban"
                }[value],
                index=0,
                help="Choose the broad urban-density category of the delivery area. A literal city name is not required."
            )

            # Section 2.1: Geolocation Coordinates
            st.markdown(f"""
            <div class="card-header-title">
                <span class="card-header-icon">📍</span> 2. Geolocation Coordinates Input
            </div>
            """, unsafe_allow_html=True)
            st.info("Indian coordinates are allowed only: Latitude 6–38° N; Longitude 68–98° E.")

            r_col1, r_col2, r_col3, r_col4 = st.columns(4)
            with r_col1:
                rest_lat = st.number_input(
                    "Restaurant Latitude",
                    value=19.0760,
                    min_value=6.0000,
                    max_value=38.0000,
                    step=0.0001,
                    format="%.4f",
                    help="Supported coordinate range: India (latitude 6–38)"
                )
            with r_col2:
                rest_lng = st.number_input(
                    "Restaurant Longitude",
                    value=72.8777,
                    min_value=68.0000,
                    max_value=98.0000,
                    step=0.0001,
                    format="%.4f",
                    help="Supported coordinate range: India (longitude 68–98)"
                )
            with r_col3:
                cust_lat = st.number_input(
                    "Customer Drop Latitude",
                    value=19.1136,
                    min_value=6.0000,
                    max_value=38.0000,
                    step=0.0001,
                    format="%.4f",
                    help="Supported coordinate range: India (latitude 6–38)"
                )
            with r_col4:
                cust_lng = st.number_input(
                    "Customer Drop Longitude",
                    value=72.8697,
                    min_value=68.0000,
                    max_value=98.0000,
                    step=0.0001,
                    format="%.4f",
                    help="Supported coordinate range: India (longitude 68–98)"
                )

            calc_dist = GeoMathUtility.haversine_distance(rest_lat, rest_lng, cust_lat, cust_lng)
            UIComponents.render_route_metrics_card(
                calc_dist=calc_dist,
                rest_lat=rest_lat,
                rest_lng=rest_lng,
                cust_lat=cust_lat,
                cust_lng=cust_lng,
            )

            st.markdown("<hr>", unsafe_allow_html=True)

            # Section 2.2: Fleet & Rider Profile
            st.markdown("""
            <div class="card-header-title">
                <span class="card-header-icon">🛵</span> 3. Delivery Fleet & Partner Profile
            </div>
            """, unsafe_allow_html=True)

            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                rider_age = st.number_input("Rider Age", min_value=18, max_value=70, value=28)
            with p_col2:
                rider_rating = st.number_input("Rider Rating (1.0 – 5.0)", min_value=1.0, max_value=5.0, value=4.8, step=0.1)
            with p_col3:
                vehicle_type = st.selectbox(
                    "Vehicle Type",
                    options=["motorcycle", "scooter", "electric_scooter", "bicycle"],
                    format_func=lambda v: {
                        "motorcycle": "Motorcycle",
                        "scooter": "Scooter",
                        "electric_scooter": "Electric Scooter",
                        "bicycle": "Bicycle"
                    }.get(v, v),
                    index=0
                )

            p_col4, p_col5 = st.columns(2)
            with p_col4:
                vehicle_cond = st.selectbox(
                    "Vehicle Condition Rating",
                    options=[0, 1, 2, 3],
                    format_func=lambda x: {
                        0: "0 (Needs Service)",
                        1: "1 (Fair)",
                        2: "2 (Good / Standard)",
                        3: "3 (Pristine Condition)"
                    }[x],
                    index=2
                )
            with p_col5:
                multiple_del = st.selectbox(
                    "Active Batch Deliveries",
                    options=[0, 1, 2, 3],
                    format_func=lambda x: f"{x} Parallel Drop (Single Dedicated)" if x == 0 else f"{x} Active Batched Deliveries",
                    index=0
                )

            st.markdown("<hr>", unsafe_allow_html=True)

            # Section 2.3: Environment & Traffic
            st.markdown("""
            <div class="card-header-title">
                <span class="card-header-icon">🌦️</span> 4. Environmental & Traffic Dynamics
            </div>
            """, unsafe_allow_html=True)

            e_col1, e_col2, e_col3 = st.columns(3)
            with e_col1:
                weather = st.selectbox(
                    "Weather Condition",
                    options=["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"],
                    format_func=lambda w: {
                        "Sunny": "Sunny / Clear",
                        "Cloudy": "Overcast / Cloudy",
                        "Windy": "High Wind",
                        "Fog": "Dense Fog",
                        "Stormy": "Thunderstorm / Rain",
                        "Sandstorms": "Dust / Sandstorm"
                    }[w],
                    index=0
                )
            with e_col2:
                traffic = st.selectbox(
                    "Road Traffic Density",
                    options=["Low", "Medium", "High", "Jam"],
                    format_func=lambda t: {
                        "Low": "Low (Free Flowing)",
                        "Medium": "Medium (Moderate)",
                        "High": "High (Heavy Peak)",
                        "Jam": "Jam (Gridlock)"
                    }[t],
                    index=2
                )
            with e_col3:
                festival = st.selectbox(
                    "Festival / Public Surge Period",
                    options=["No", "Yes"],
                    format_func=lambda f: "Yes (Festival Rush)" if f == "Yes" else "No (Standard Day)",
                    index=0
                )

            st.markdown("<hr>", unsafe_allow_html=True)

            # Section 2.4: Order Details
            st.markdown("""
            <div class="card-header-title">
                <span class="card-header-icon">📦</span> 5. Order Information & Dispatch Time
            </div>
            """, unsafe_allow_html=True)

            order_id = "ORD-92841"
            o_col1, o_col2, o_col3 = st.columns(3)
            with o_col1:
                order_date = st.text_input("Order Date (DD-MM-YYYY)", value=datetime.today().strftime("%d-%m-%Y"))
            with o_col2:
                time_ordered = st.text_input("Order Placed Time (HH:MM)", value=datetime.now().strftime("%H:%M"))
            with o_col3:
                order_type = st.selectbox(
                    "Order Category",
                    options=["Meal", "Snack", "Drinks", "Buffet"],
                    format_func=lambda o: {
                        "Meal": "Full Meal",
                        "Snack": "Quick Snack",
                        "Drinks": "Beverages / Drinks",
                        "Buffet": "Buffet Feast"
                    }[o],
                    index=0
                )

            submit_btn = st.form_submit_button("Calculate Estimated Delivery Time", use_container_width=True)

        # Prediction Execution & Presentation
        if submit_btn:
            payload = {
                "ID": order_id,
                "Delivery_person_ID": "GENERICRES0001",
                "Delivery_person_Age": float(rider_age),
                "Delivery_person_Ratings": float(rider_rating),
                "Restaurant_latitude": float(rest_lat),
                "Restaurant_longitude": float(rest_lng),
                "Delivery_location_latitude": float(cust_lat),
                "Delivery_location_longitude": float(cust_lng),
                "Order_Date": order_date.strip(),
                "Time_Orderd": time_ordered.strip(),
                "Weather_conditions": str(weather),
                "Road_traffic_density": str(traffic),
                "Vehicle_condition": int(vehicle_cond),
                "Type_of_order": str(order_type),
                "Type_of_vehicle": str(vehicle_type),
                "multiple_deliveries": float(multiple_del),
                "Festival": str(festival),
                "City": str(city_type)
            }

            client = DeliveryPredictionClient(BACKEND_URL)
            with st.spinner("Running stacking ensemble inference..."):
                # Temporarily disabled (XAI / SHAP):
                # success, result, error_message = client.explain_delivery_time(payload)
                #
                # # Fallback to standard predict if /explain not reachable
                # if not success:
                #     success, result, error_message = client.predict_delivery_time(payload)
                #     explanation = None
                # else:
                #     explanation = result.get("explanation") if result else None
                success, result, error_message = client.predict_delivery_time(payload)

                if success and result:
                    eta_minutes = round(result["estimated_delivery_minutes"])
                    SessionStateManager.store_prediction_result(payload, eta_minutes)  # , explanation

                    UIComponents.render_prediction_results_showcase(
                        eta_minutes=eta_minutes,
                        calc_dist=calc_dist,
                        traffic=traffic,
                        weather=weather,
                        rider_rating=rider_rating,
                        time_ordered=time_ordered,
                        area_label=f"{city_type} delivery area"
                    )

                    # Temporarily disabled (XAI tab notice):
                    # st.markdown("""
                    # <div style="margin-top: 18px; padding: 12px 18px; border-radius: 10px; background: rgba(37, 99, 235, 0.12); border: 1px solid rgba(96, 165, 250, 0.35); display: flex; align-items: center; justify-content: space-between;">
                    #     <div style="color: #cbd5e1; font-size: 0.92rem;">
                    #         🔍 <strong>Explainable AI Intelligence Ready:</strong> Switch to the <b>'🔍 Explainable AI (XAI)'</b> tab above to view the exact SHAP factor breakdown, positive delays, and speedup attributions!
                    #     </div>
                    # </div>
                    # """, unsafe_allow_html=True)
                else:
                    st.error(error_message)

    # Temporarily disabled (Explainable AI & Evidently AI tabs):
    # with tab_xai:
    #     # Fetch global feature importance
    #     client = DeliveryPredictionClient(BACKEND_URL)
    #     succ_global, res_global, _ = client.get_global_explanation()
    #     global_imp = (res_global.get("global_importance") or res_global.get("ranking")) if (succ_global and res_global) else None
    #
    #     latest_exp = SessionStateManager.get_latest_explanation()
    #     latest_pay = SessionStateManager.get_latest_payload()
    #
    #     UIComponents.render_explainable_ai_dashboard(
    #         latest_explanation=latest_exp,
    #         latest_payload=latest_pay,
    #         global_importance=global_imp,
    #         api_client=client
    #     )
    #
    # with tab_monitoring:
    #     client = DeliveryPredictionClient(BACKEND_URL)
    #     UIComponents.render_evidently_monitoring_dashboard(api_client=client)


if __name__ == "__main__":
    main()
