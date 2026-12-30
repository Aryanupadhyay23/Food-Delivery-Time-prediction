import pandas as pd
import streamlit as st
# import streamlit.components.v1 as components_v1

try:
    from frontend.utils import TimeWindowUtility
except ImportError:
    from utils import TimeWindowUtility


class UIComponents:
    """Renders modular UI sections, forms, metrics, and cards."""

#     @staticmethod
#     def _get_default_global_importance():
#         """Fallback global feature importance ranking across 45,000+ deliveries."""
#         return [
#             {
#                 "rank": 1,
#                 "feature": "Road Traffic Density",
#                 "icon": "🚦",
#                 "importance_pct": 28.4,
#                 "mean_abs_impact_mins": 5.8,
#                 "description": "Primary determinant of urban delivery bottlenecks, especially during Jam & High traffic."
#             },
#             {
#                 "rank": 2,
#                 "feature": "Route Distance",
#                 "icon": "📏",
#                 "importance_pct": 24.6,
#                 "mean_abs_impact_mins": 5.1,
#                 "description": "Direct travel time requirement scaling linearly with road distance between restaurant & drop-off."
#             },
#             {
#                 "rank": 3,
#                 "feature": "Delivery Partner Rating",
#                 "icon": "⭐",
#                 "importance_pct": 14.8,
#                 "mean_abs_impact_mins": 3.1,
#                 "description": "High-rated riders (4.8 - 5.0) navigate faster, take optimized shortcuts, and reduce handoff delay."
#             },
#             {
#                 "rank": 4,
#                 "feature": "Weather Conditions",
#                 "icon": "🌧️",
#                 "importance_pct": 12.3,
#                 "mean_abs_impact_mins": 2.6,
#                 "description": "Storms, heavy fog, and sandstorms impair visibility and reduce two-wheeler driving speeds."
#             },
#             {
#                 "rank": 5,
#                 "feature": "Active Batched Orders",
#                 "icon": "📦",
#                 "importance_pct": 8.7,
#                 "mean_abs_impact_mins": 1.8,
#                 "description": "Additional simultaneous drop-offs add 2–4 minutes per sequential stop along the route."
#             },
#             {
#                 "rank": 6,
#                 "feature": "Vehicle Condition Rating",
#                 "icon": "🛵",
#                 "importance_pct": 5.2,
#                 "mean_abs_impact_mins": 1.1,
#                 "description": "Well-maintained vehicles (Rating 2-3) prevent mechanical slowdowns and ensure consistent transit."
#             },
#             {
#                 "rank": 7,
#                 "feature": "Rider Age & Experience",
#                 "icon": "👤",
#                 "importance_pct": 3.4,
#                 "mean_abs_impact_mins": 0.7,
#                 "description": "Riders between 24–35 show optimal familiarity with urban metro shortcuts and traffic patterns."
#             },
#             {
#                 "rank": 8,
#                 "feature": "Vehicle Type Profile",
#                 "icon": "🏍️",
#                 "importance_pct": 2.6,
#                 "mean_abs_impact_mins": 0.5,
#                 "description": "Motorcycles and scooters cut through congestion quicker than bicycles on longer routes."
#             }
#         ]

    @staticmethod
    def render_hero_banner():
        """Renders the top branding hero banner."""
        st.markdown("""
        <div class="hero-container">
            <div class="top-badge-row">
                <div class="brand-badge">
                    <span class="pulse-dot"></span> AI LOGISTICS ENGINE
                </div>
                <div style="display: flex; gap: 8px; flex-wrap: wrap;">
                    <div class="stat-pill">Stacking Ensemble (LightGBM + RF)</div>
                    <div class="stat-pill">Mean Error: <strong>±3.2 mins</strong></div>
                    <div class="stat-pill">Latency: <strong>&lt;15ms</strong></div>
                    <div class="stat-pill"><strong>City-Agnostic Coverage</strong></div>
                </div>
            </div>
            <div class="hero-title">Food Delivery Time Prediction</div>
            <div class="hero-subtitle">
                Calibrated arrival estimation powered by stacked machine learning. 
                Estimates door-to-door transit time considering distance, road traffic, weather conditions, and fleet capacity.
            </div>
        </div>
        """, unsafe_allow_html=True)

    @staticmethod
    def render_route_metrics_card(
        calc_dist: float,
        rest_lat: float,
        rest_lng: float,
        cust_lat: float,
        cust_lng: float
    ):
        """Renders route indicators and the coordinate-driven route map."""
        st.markdown(
            f"**Route Distance:** <span class='route-dist-badge'>{calc_dist} km</span>",
            unsafe_allow_html=True
        )

        if calc_dist > 25.0:
            st.warning(f"Notice ({calc_dist} km): Route exceeds standard delivery radius (<20 km).")

        with st.expander("Preview Route Map (Restaurant & Customer Drop)", expanded=False):
            map_data = pd.DataFrame([
                {"lat": rest_lat, "lon": rest_lng, "label": "Restaurant"},
                {"lat": cust_lat, "lon": cust_lng, "label": "Customer Drop"}
            ])
            st.map(map_data, zoom=12, use_container_width=True)

    @staticmethod
    def render_prediction_results_showcase(
        eta_minutes: int,
        calc_dist: float,
        traffic: str,
        weather: str,
        rider_rating: float,
        time_ordered: str,
        area_label: str
    ):
        """Displays the calculated ETA card and context metric insight tiles."""
        tier_class, tier_label = TimeWindowUtility.classify_speed_tier(eta_minutes)
        arrival_window = TimeWindowUtility.compute_arrival_window(time_ordered, eta_minutes, area_label)

        # Luminous ETA Card
        st.markdown(f"""
        <div class="result-container">
            <span class="pill-badge {tier_class}">{tier_label}</span>
            <div class="eta-display">{eta_minutes}</div>
            <div class="eta-unit-label">MINUTES TOTAL TRANSIT</div>
            <div class="arrival-text">{arrival_window}</div>
        </div>
        """, unsafe_allow_html=True)

        # 4 Context Metric Insight Tiles
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="insight-tile">
                <div class="insight-label">Route Distance</div>
                <div class="insight-value">{calc_dist} km</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="insight-tile">
                <div class="insight-label">Traffic State</div>
                <div class="insight-value">{traffic}</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="insight-tile">
                <div class="insight-label">Weather State</div>
                <div class="insight-value">{weather}</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="insight-tile">
                <div class="insight-label">Rider Rating</div>
                <div class="insight-value">★ {rider_rating}</div>
            </div>
            """, unsafe_allow_html=True)

#     @staticmethod
#     def render_explainable_ai_dashboard(
#         latest_explanation: dict = None,
#         latest_payload: dict = None,
#         global_importance: list = None,
#         api_client=None
#     ):
#         """Renders comprehensive SHAP local factor attributions, global importance, and what-if simulation."""
#         st.markdown("""
#         <div class="xai-hero-banner">
#             <div class="xai-hero-title">
#                 <span>🔍</span> Explainable AI (XAI) Intelligence Center
#             </div>
#             <div class="xai-hero-sub">
#                 Axiomatic game-theoretic transparency powered by <strong>SHAP (SHapley Additive exPlanations)</strong>.
#                 Uncovers the exact minute-by-minute drivers behind the Stacking Ensemble's predictions.
#             </div>
#         </div>
#         """, unsafe_allow_html=True)

#         # ── SECTION 1: Local Order Explanation ────────────────────────────────
#         st.markdown("### 🎯 1. Order-Level Factor Attribution (Local SHAP)")

#         if latest_explanation and "attributions" in latest_explanation:
#             pred_eta = latest_explanation.get("predicted_time_minutes", 30.0)
#             base_eta = latest_explanation.get("base_value_minutes", 25.4)
#             net_impact = latest_explanation.get("net_impact_minutes", round(pred_eta - base_eta, 1))
#             attributions = latest_explanation.get("attributions", [])
#             delay_factors = latest_explanation.get("delay_factors", [])
#             speedup_factors = latest_explanation.get("speedup_factors", [])

#             # 3-Card Summary Grid
#             st.markdown(f"""
#             <div class="xai-summary-grid">
#                 <div class="xai-summary-card">
#                     <div class="xai-card-title">Dataset Expected Baseline</div>
#                     <div class="xai-card-value" style="color: #94a3b8;">{base_eta} <span style="font-size: 1rem;">min</span></div>
#                     <div class="xai-card-sub">Average door-to-door transit time</div>
#                 </div>
#                 <div class="xai-summary-card {'highlight' if abs(net_impact) > 0 else ''}">
#                     <div class="xai-card-title">Net Environmental Shift (Δ)</div>
#                     <div class="xai-card-value" style="color: {'#f87171' if net_impact > 0 else '#34d399'};">
#                         {'+' if net_impact > 0 else ''}{net_impact} <span style="font-size: 1rem;">min</span>
#                     </div>
#                     <div class="xai-card-sub">Cumulative sum of all order factors</div>
#                 </div>
#                 <div class="xai-summary-card">
#                     <div class="xai-card-title">Calibrated Arrival Prediction</div>
#                     <div class="xai-card-value" style="color: #60a5fa;">{pred_eta} <span style="font-size: 1rem;">min</span></div>
#                     <div class="xai-card-sub">Baseline + Net Attributions</div>
#                 </div>
#             </div>
#             """, unsafe_allow_html=True)

#             # Attribution Breakdown List
#             col_del, col_spd = st.columns(2)

#             with col_del:
#                 st.markdown("##### 🔺 Delay Contributors (+Minutes)")
#                 if delay_factors:
#                     for f in delay_factors:
#                         st.markdown(f"""
#                         <div class="attribution-item">
#                             <div class="attribution-left">
#                                 <div class="attr-icon">{f['icon']}</div>
#                                 <div>
#                                     <div class="attr-name">{f['name']}</div>
#                                     <div class="attr-desc">{f['description']}</div>
#                                 </div>
#                             </div>
#                             <div style="display: flex; align-items: center; gap: 8px;">
#                                 <span class="attr-val-badge">{f['display_value']}</span>
#                                 <span class="attr-impact-pill delay">+{f['impact_minutes']} min</span>
#                             </div>
#                         </div>
#                         """, unsafe_allow_html=True)
#                 else:
#                     st.info("No significant factors delayed this order.")

#             with col_spd:
#                 st.markdown("##### 🔻 Speedup Contributors (-Minutes)")
#                 if speedup_factors:
#                     for f in speedup_factors:
#                         st.markdown(f"""
#                         <div class="attribution-item">
#                             <div class="attribution-left">
#                                 <div class="attr-icon">{f['icon']}</div>
#                                 <div>
#                                     <div class="attr-name">{f['name']}</div>
#                                     <div class="attr-desc">{f['description']}</div>
#                                 </div>
#                             </div>
#                             <div style="display: flex; align-items: center; gap: 8px;">
#                                 <span class="attr-val-badge">{f['display_value']}</span>
#                                 <span class="attr-impact-pill speedup">{f['impact_minutes']} min</span>
#                             </div>
#                         </div>
#                         """, unsafe_allow_html=True)
#                 else:
#                     st.info("No significant factors reduced transit time for this order.")

#             # Visual Bar Chart of Contributions
#             with st.expander("📊 View Graphical Attribution Waterfall Breakdown", expanded=True):
#                 chart_data = []
#                 for a in attributions:
#                     chart_data.append({
#                         "Feature": f"{a['icon']} {a['name']}",
#                         "Impact (Minutes)": a['impact_minutes'],
#                         "Type": "Delay (+)" if a['impact_minutes'] > 0 else "Speedup (-)"
#                     })
#                 if chart_data:
#                     df_chart = pd.DataFrame(chart_data).set_index("Feature")
#                     st.bar_chart(df_chart["Impact (Minutes)"], use_container_width=True)

#         else:
#             st.info("💡 **No active prediction recorded yet.** Run an order prediction in the **'🚀 Live Delivery Prediction'** tab above to see order-level SHAP attributions.")

#         st.markdown("<hr>", unsafe_allow_html=True)

#         # ── SECTION 2: Global Model Intelligence ──────────────────────────────
#         st.markdown("### 🌍 2. Fleet-Wide Global Feature Importance")
#         st.markdown("""
#             Aggregated across 45,000+ deliveries using broad delivery-area categories.
#         Shows which operational factors carry the strongest predictive weight across the entire stacking ensemble.
#         """)

#         global_data = global_importance or UIComponents._get_default_global_importance()
#         # If global_data items come from shap_global_importance.json (ranking format), adapt them
#         adapted_global_data = []
#         for i, item in enumerate(global_data):
#             feat_name = item.get("feature", "Factor")
#             pct = item.get("importance_pct", item.get("importance_percentage", 0.0))
#             score = item.get("mean_abs_impact_mins", item.get("importance_score", 0.0))
#             icon = item.get("icon")
#             if not icon:
#                 # Assign intuitive icon if missing from raw json
#                 icon_map = {
#                     "traffic": "🚦", "weather": "🌧️", "distance": "📏",
#                     "rating": "⭐", "vehicle": "🛵", "age": "👤",
#                     "delivery": "📦", "city": "🏙️", "festival": "🎉"
#                 }
#                 icon = "📊"
#                 for k, ic in icon_map.items():
#                     if k in feat_name.lower():
#                         icon = ic
#                         break
#             desc = item.get("description", f"Aggregated impact: {round(float(pct), 1)}% across fleet deliveries.")
#             adapted_global_data.append({
#                 "rank": item.get("rank", i + 1),
#                 "feature": feat_name.replace("_", " ").title(),
#                 "icon": icon,
#                 "importance_pct": round(float(pct), 1),
#                 "mean_abs_impact_mins": round(float(score), 2),
#                 "description": desc
#             })

#         cols = st.columns(2)
#         for i, item in enumerate(adapted_global_data):
#             with cols[i % 2]:
#                 st.markdown(f"""
#                 <div class="attribution-item">
#                     <div class="attribution-left">
#                         <div class="attr-icon">{item.get('icon', '📌')}</div>
#                         <div>
#                             <div class="attr-name">#{item.get('rank', i+1)} {item.get('feature')}</div>
#                             <div class="attr-desc">{item.get('description', '')}</div>
#                         </div>
#                     </div>
#                     <div style="text-align: right;">
#                         <span class="attr-val-badge" style="font-weight: 700; color: #60a5fa;">
#                             {item.get('importance_pct', 0.0)}% Weight
#                         </span>
#                         <div style="font-size: 0.76rem; color: #94a3b8; margin-top: 2px;">
#                             ±{item.get('mean_abs_impact_mins', 0.0)}m avg
#                         </div>
#                     </div>
#                 </div>
#                 """, unsafe_allow_html=True)

#         st.markdown("<hr>", unsafe_allow_html=True)

#         # ── SECTION 3: What-If Counterfactual Sandbox ─────────────────────────
#         st.markdown("### 🧪 3. What-If Counterfactual Scenario Simulator")
#         st.markdown("""
#         Test operational scenarios to evaluate how changing specific conditions impacts the predicted delivery window.
#         """)

#         if not latest_payload or not latest_explanation:
#             st.info("Run a prediction first to activate the full counterfactual simulator.")
#         else:
#             scenario = dict(latest_payload)
#             st.caption("Change any model input below, then run the complete stacking model on the new scenario.")

#             with st.expander("📍 Route and delivery-area context", expanded=False):
#                 route_a, route_b, route_c, route_d = st.columns(4)
#                 with route_a:
#                     scenario["Restaurant_latitude"] = st.number_input("Restaurant latitude", 6.0, 38.0, float(scenario.get("Restaurant_latitude", 19.076)), format="%.4f", key="cf_rest_lat", help="Supported region: India")
#                 with route_b:
#                     scenario["Restaurant_longitude"] = st.number_input("Restaurant longitude", 68.0, 98.0, float(scenario.get("Restaurant_longitude", 72.8777)), format="%.4f", key="cf_rest_lng", help="Supported region: India")
#                 with route_c:
#                     scenario["Delivery_location_latitude"] = st.number_input("Drop latitude", 6.0, 38.0, float(scenario.get("Delivery_location_latitude", 19.1136)), format="%.4f", key="cf_drop_lat", help="Supported region: India")
#                 with route_d:
#                     scenario["Delivery_location_longitude"] = st.number_input("Drop longitude", 68.0, 98.0, float(scenario.get("Delivery_location_longitude", 72.8697)), format="%.4f", key="cf_drop_lng", help="Supported region: India")
#                 scenario["City"] = st.selectbox("Delivery area type", ["Metropolitian", "Urban", "Semi-Urban"], index=["Metropolitian", "Urban", "Semi-Urban"].index(scenario.get("City", "Metropolitian")) if scenario.get("City", "Metropolitian") in ["Metropolitian", "Urban", "Semi-Urban"] else 0, key="cf_city_type")

#             with st.expander("🛵 Rider and vehicle inputs", expanded=True):
#                 rider_a, rider_b, rider_c = st.columns(3)
#                 with rider_a:
#                     scenario["Delivery_person_Age"] = st.number_input("Rider age", 18, 70, int(float(scenario.get("Delivery_person_Age", 29))), key="cf_age")
#                 with rider_b:
#                     scenario["Delivery_person_Ratings"] = st.slider("Rider rating", 1.0, 5.0, float(scenario.get("Delivery_person_Ratings", 4.8)), 0.1, key="cf_rating")
#                 with rider_c:
#                     scenario["Type_of_vehicle"] = st.selectbox("Vehicle type", ["motorcycle", "scooter", "electric_scooter", "bicycle"], index=["motorcycle", "scooter", "electric_scooter", "bicycle"].index(scenario.get("Type_of_vehicle", "motorcycle")) if scenario.get("Type_of_vehicle", "motorcycle") in ["motorcycle", "scooter", "electric_scooter", "bicycle"] else 0, key="cf_vehicle")
#                 vehicle_a, vehicle_b = st.columns(2)
#                 with vehicle_a:
#                     scenario["Vehicle_condition"] = st.selectbox("Vehicle condition", [0, 1, 2, 3], index=int(scenario.get("Vehicle_condition", 2)), key="cf_vehicle_condition")
#                 with vehicle_b:
#                     scenario["multiple_deliveries"] = st.selectbox("Active batched deliveries", [0, 1, 2, 3], index=int(float(scenario.get("multiple_deliveries", 0))), key="cf_multiple")

#             with st.expander("🌦️ Environment and order inputs", expanded=True):
#                 env_a, env_b, env_c, env_d = st.columns(4)
#                 with env_a:
#                     scenario["Weather_conditions"] = st.selectbox("Weather", ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"], index=0, key="cf_weather")
#                 with env_b:
#                     scenario["Road_traffic_density"] = st.selectbox("Traffic", ["Low", "Medium", "High", "Jam"], index=1, key="cf_traffic")
#                 with env_c:
#                     scenario["Festival"] = st.selectbox("Festival period", ["No", "Yes"], index=0, key="cf_festival")
#                 with env_d:
#                     scenario["Type_of_order"] = st.selectbox("Order type", ["Meal", "Snack", "Drinks", "Buffet"], index=0, key="cf_order_type")
#                 date_a, date_b = st.columns(2)
#                 with date_a:
#                     scenario["Order_Date"] = st.text_input("Order date (DD-MM-YYYY)", scenario.get("Order_Date", "07-11-2026"), key="cf_order_date")
#                 with date_b:
#                     scenario["Time_Orderd"] = st.text_input("Order time (HH:MM)", scenario.get("Time_Orderd", "19:30"), key="cf_order_time")

#             if st.button("🚀 Run Full-Model Counterfactual", type="primary", use_container_width=True, key="run_counterfactual"):
#                 with st.spinner("Re-evaluating the complete stacking model..."):
#                     ok, result, error = api_client.explain_delivery_time(scenario) if api_client else (False, None, "Backend client unavailable")
#                 if ok and result:
#                     cf_eta = float(result.get("estimated_delivery_minutes", 0.0))
#                     original_eta = float(latest_explanation.get("predicted_time_minutes", cf_eta))
#                     shift = round(cf_eta - original_eta, 1)
#                     shift_color = "#f87171" if shift > 0 else "#34d399"
#                     st.markdown(f"""
#                     <div class="xai-counterfactual-result">
#                         <div><div class="xai-card-title">Counterfactual ETA</div><div class="xai-card-value" style="color:#60a5fa;">{cf_eta:.1f} <span style="font-size:1rem;">min</span></div></div>
#                         <div><div class="xai-card-title">Change vs current order</div><div class="xai-card-value" style="color:{shift_color};">{'+' if shift > 0 else ''}{shift:.1f} <span style="font-size:1rem;">min</span></div></div>
#                         <div><div class="xai-card-sub">The result uses the complete stacking model and refreshed SHAP explanation.</div></div>
#                     </div>
#                     """, unsafe_allow_html=True)
#                     cf_exp = result.get("explanation")
#                     if cf_exp and cf_exp.get("top_driver"):
#                         st.success(f"Top counterfactual driver: {cf_exp['top_driver'].get('name')} ({cf_exp['top_driver'].get('impact_minutes')} min)")
#                 else:
#                     st.error(f"Counterfactual failed: {error}")

#     @staticmethod
#     def render_evidently_monitoring_dashboard(api_client):
#         """
#         Renders the comprehensive Evidently AI Data Drift & Production Inference Logging dashboard.
#         Includes health status, per-feature drift table, embedded interactive HTML report,
#         local CSV logs viewer, and real-time drift simulation sandbox.
#         """
#         # Header Row with Actions
#         hdr_col1, hdr_col2 = st.columns([3, 1])
#         with hdr_col1:
#             st.markdown("""
#             <div class="card-header-title" style="margin-bottom: 4px;">
#                 <span class="card-header-icon" style="background: rgba(16, 185, 129, 0.2); border-color: rgba(52, 211, 153, 0.4); color: #6ee7b7;">🛡️</span>
#                 <span>Evidently AI: Continuous Data Drift & Model Monitoring</span>
#             </div>
#             <div style="font-size: 0.88rem; color: #94a3b8; margin-bottom: 18px;">
#                 Automated statistical drift detection comparing baseline training data against live production inference requests. 
#                 All inference queries are persisted locally in <code>backend/data/production_inference_logs.csv</code>.
#             </div>
#             """, unsafe_allow_html=True)

#         with hdr_col2:
#             st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
#             if st.button("🔄 Refresh Drift Analysis", use_container_width=True, key="refresh_drift_btn"):
#                 with st.spinner("Running Evidently AI statistical tests..."):
#                     ok_refresh, res_refresh, err_refresh = api_client.refresh_drift_report()
#                     if ok_refresh:
#                         st.toast("Evidently AI drift analysis updated successfully!", icon="✅")
#                     else:
#                         st.error(f"Failed to refresh drift analysis: {err_refresh}")
#                 st.rerun()

#         # Fetch Drift Summary
#         with st.spinner("Loading Evidently AI monitoring telemetry..."):
#             ok, summary, err = api_client.get_drift_summary()

#         if not ok or not summary:
#             st.warning(f"Could not load drift monitoring telemetry: {err}. Please ensure the backend is running.")
#             return

#         if summary.get("status") == "no_data":
#             st.info("No real predictions have been logged yet. Make predictions from the Live Delivery Prediction tab, then refresh this dashboard.")
#             return

#         dataset_drift = summary.get("dataset_drift", False)
#         drift_share_pct = summary.get("drift_share_pct", 0.0)
#         num_drifted = summary.get("number_of_drifted_features", 0)
#         cur_samples = summary.get("current_sample_size", 0)
#         ref_samples = summary.get("reference_sample_size", 0)
#         evaluated_at = summary.get("evaluated_at", "Just now")
#         features_list = summary.get("features", [])
#         total_features = summary.get("total_monitored_features", len(features_list) or 11)

#         # ── Health Status Banner ─────────────────────────────────────────────
#         if dataset_drift:
#             st.markdown(f"""
#             <div class="drift-status-banner drifted">
#                 <div class="drift-banner-text">
#                     <div class="drift-banner-title drifted">
#                         <span>⚠️</span> DATASET DRIFT DETECTED
#                     </div>
#                     <div class="drift-banner-desc">
#                         {num_drifted} of {total_features} monitored features ({drift_share_pct}%) have statistically drifted from the training baseline (p &lt; 0.05). 
#                         Model inference confidence may degrade under these operational conditions.
#                     </div>
#                 </div>
#                 <div class="drift-pill drifted">DRIFT ALERT</div>
#             </div>
#             """, unsafe_allow_html=True)
#         else:
#             st.markdown(f"""
#             <div class="drift-status-banner healthy">
#                 <div class="drift-banner-text">
#                     <div class="drift-banner-title healthy">
#                         <span>🛡️</span> SYSTEM HEALTHY: NO DATA DRIFT DETECTED
#                     </div>
#                     <div class="drift-banner-desc">
#                         Production feature distributions closely match the baseline training distribution ({drift_share_pct}% drift share &lt; 50% threshold).
#                         Evaluated against {cur_samples} production inference records.
#                     </div>
#                 </div>
#                 <div class="drift-pill stable">HEALTHY &bull; STABLE</div>
#             </div>
#             """, unsafe_allow_html=True)

#         # ── 4 KPI Telemetry Cards ────────────────────────────────────────────
#         m_col1, m_col2, m_col3, m_col4 = st.columns(4)
#         with m_col1:
#             st.markdown(f"""
#             <div class="xai-summary-card">
#                 <div class="xai-metric-label">Dataset Health</div>
#                 <div class="xai-metric-value" style="font-size: 1.45rem; color: {'#f87171' if dataset_drift else '#34d399'};">
#                     {'⚠️ DRIFT' if dataset_drift else '✅ STABLE'}
#                 </div>
#                 <div class="xai-metric-sub">Evidently 0.7 Metric</div>
#             </div>
#             """, unsafe_allow_html=True)

#         with m_col2:
#             st.markdown(f"""
#             <div class="xai-summary-card">
#                 <div class="xai-metric-label">Drift Share</div>
#                 <div class="xai-metric-value" style="font-size: 1.45rem; color: {'#f87171' if drift_share_pct >= 50 else '#60a5fa'};">
#                     {drift_share_pct}%
#                 </div>
#                 <div class="xai-metric-sub">Threshold: 50% Share</div>
#             </div>
#             """, unsafe_allow_html=True)

#         with m_col3:
#             st.markdown(f"""
#             <div class="xai-summary-card">
#                 <div class="xai-metric-label">Drifted Features</div>
#                 <div class="xai-metric-value" style="font-size: 1.45rem; color: {'#f87171' if num_drifted > 0 else '#e2e8f0'};">
#                     {num_drifted} <span style="font-size: 0.95rem; color: #64748b;">/ {total_features}</span>
#                 </div>
#                 <div class="xai-metric-sub">p-value &lt; 0.05</div>
#             </div>
#             """, unsafe_allow_html=True)

#         with m_col4:
#             st.markdown(f"""
#             <div class="xai-summary-card">
#                 <div class="xai-metric-label">Inference Logged (CSV)</div>
#                 <div class="xai-metric-value" style="font-size: 1.45rem; color: #38bdf8;">
#                     {cur_samples}
#                 </div>
#                 <div class="xai-metric-sub">Ref Baseline: {ref_samples} rows</div>
#             </div>
#             """, unsafe_allow_html=True)

#         st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

#         # ── Sub-tabs for Detailed Exploration ────────────────────────────────
#         sub_tab1, sub_tab2, sub_tab3 = st.tabs([
#             "📊 Feature Drift Breakdown",
#             "🛡️ Interactive Evidently Report (HTML)",
#             "📁 Local Production Inference Logs (CSV)"
#         ])

#         # Subtab 1: Feature Breakdown Table
#         with sub_tab1:
#             st.markdown("##### 🔍 Per-Feature Covariate Drift Scores")
#             st.caption(f"Last statistical evaluation computed at: {evaluated_at}. Statistical tests applied: Kolmogorov-Smirnov (Numerical) and Chi-Square / Wasserstein (Categorical).")

#             rows = []
#             for f in features_list:
#                 status_pill = "🔴 DRIFTED" if f["drift_detected"] else "🟢 STABLE"
#                 rows.append({
#                     "Feature": f"{f.get('icon', '')} {f.get('display_name', f['column_name'])}",
#                     "Type": f.get("feature_type", "Numerical"),
#                     "Status": status_pill,
#                     "Drift Score (p-value)": f"{f.get('drift_score', 1.0):.4f}",
#                     "Threshold": f"p < {f.get('threshold', 0.05)}",
#                     "Statistical Test": f.get("stattest_name", "K-S test")
#                 })

#             if rows:
#                 df_table = pd.DataFrame(rows)
#                 st.dataframe(
#                     df_table,
#                     use_container_width=True,
#                     hide_index=True,
#                     column_config={
#                         "Feature": st.column_config.TextColumn("Monitored Feature", width="medium"),
#                         "Type": st.column_config.TextColumn("Type", width="small"),
#                         "Status": st.column_config.TextColumn("Drift Status", width="small"),
#                         "Drift Score (p-value)": st.column_config.TextColumn("Statistical Score", width="small"),
#                         "Threshold": st.column_config.TextColumn("Threshold", width="small"),
#                         "Statistical Test": st.column_config.TextColumn("Test Applied", width="medium")
#                     }
#                 )

#         # Subtab 2: Embedded Interactive Evidently Report
#         with sub_tab2:
#             st.markdown("##### 🌐 Embedded Interactive Evidently AI HTML Dashboard")
#             st.caption("Complete Evidently HTML report with distribution curves, quantile charts, and statistical drift tests.")

#             html_ok, html_content, html_err = api_client.get_drift_html()
#             if html_ok and html_content:
#                 # Download Button for the HTML report
#                 st.download_button(
#                     label="📥 Download Standalone Evidently HTML Report",
#                     data=html_content,
#                     file_name="evidently_data_drift_report.html",
#                     mime="text/html",
#                     key="download_evidently_html_btn"
#                 )
#                 # Embed HTML directly in Streamlit
#                 components_v1.html(html_content, height=850, scrolling=True)
#             else:
#                 st.warning(f"Could not load Evidently HTML dashboard: {html_err}")

#         # Subtab 3: Local CSV Inference Logs
#         with sub_tab3:
#             st.markdown("##### 📁 Local CSV Production Inference Logs")
#             st.markdown("""
#             All predictions made through the API or UI are appended to <code>backend/data/production_inference_logs.csv</code> 
#             with input parameters and predicted delivery duration.
#             """, unsafe_allow_html=True)

#             log_ok, log_res, log_err = api_client.get_inference_logs(limit=100)
#             if log_ok and log_res:
#                 logs_data = log_res.get("logs", [])
#                 st.markdown(f"<span class='csv-log-badge'>📄 backend/data/production_inference_logs.csv &bull; Showing latest {len(logs_data)} records</span>", unsafe_allow_html=True)
#                 st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

#                 if logs_data:
#                     df_logs = pd.DataFrame(logs_data)
#                     # Download CSV Button
#                     csv_bytes = df_logs.to_csv(index=False).encode("utf-8")
#                     st.download_button(
#                         label="📥 Export Inference Logs to CSV",
#                         data=csv_bytes,
#                         file_name="production_inference_logs.csv",
#                         mime="text/csv",
#                         key="download_csv_logs_btn"
#                     )
#                     st.dataframe(df_logs, use_container_width=True, hide_index=True)
#                 else:
#                     st.info("No inference logs recorded yet. Send a prediction from Tab 1 to see it appear here!")
#             else:
#                 st.error(f"Failed to load logs: {log_err}")


