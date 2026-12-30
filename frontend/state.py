"""
Session State Management & Reactive City Synchronizer
"""

import streamlit as st


class SessionStateManager:
    """Stores prediction and explanation state for the Streamlit session."""

    @staticmethod
    def initialize():
        if "latest_prediction" not in st.session_state:
            st.session_state.latest_prediction = None
        if "latest_payload" not in st.session_state:
            st.session_state.latest_payload = None
        # Temporarily disabled (XAI / SHAP):
        # if "latest_explanation" not in st.session_state:
        #     st.session_state.latest_explanation = None

    @staticmethod
    def store_prediction_result(payload: dict, eta_minutes: int):  # , explanation: dict = None
        st.session_state.latest_payload = payload
        st.session_state.latest_prediction = eta_minutes
        # st.session_state.latest_explanation = explanation

    @staticmethod
    def get_latest_prediction():
        return st.session_state.get("latest_prediction")

    @staticmethod
    def get_latest_payload():
        return st.session_state.get("latest_payload")

    # Temporarily disabled (XAI / SHAP):
    # @staticmethod
    # def get_latest_explanation():
    #     return st.session_state.get("latest_explanation")

