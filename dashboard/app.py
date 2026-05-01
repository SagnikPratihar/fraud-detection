import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()

DB_URL = "mysql+pymysql://fraud_user:fraud_pass@localhost:3307/fraud_db"

engine = create_engine(DB_URL)

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="",
    layout="wide"
)

st.title("Fraud Detection Monitor")
st.markdown("Real-time monitoring of fraud predictions")

st.markdown(
    '<meta http-equiv="refresh" content="5">',
    unsafe_allow_html=True
)

@st.cache_data(ttl=5)
def load_data():
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT * FROM prediction_logs ORDER BY created_at DESC"),
            conn
        )
    return df

df = load_data()

if df.empty:
    st.warning("No predictions yet. Send some transactions to the API first!")
    st.stop()
    

fraud_df = df[df['is_fraud'] == 1]
avg_fraud_prob = fraud_df['final_score'].mean() if len(fraud_df) > 0 else 0

# Top metrics 
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Predictions", len(df))
col2.metric("Fraud Detected", int(df['is_fraud'].sum()))
col3.metric("Fraud Rate", f"{df['is_fraud'].mean()*100:.2f}%")
col4.metric("Avg Probability (All)", f"{df['final_score'].mean():.4f}")
col5.metric("Avg Probability (Fraud)", f"{avg_fraud_prob:.4f}")

st.divider()

# Recent predictions table 
st.subheader("Recent Predictions")
table_df = df[['id','amount','is_fraud','final_score','velocity_score','hour_of_day','created_at']].head(10)
st.markdown(table_df.to_html(index=False), unsafe_allow_html=True)

st.divider()

# Charts
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Fraud Probability Distribution")
    fig, ax = plt.subplots()
    ax.hist(df['final_score'], bins=20, color='steelblue', edgecolor='white')
    ax.axvline(0.5, color='crimson', linestyle='--', label='Threshold (0.5)')
    ax.set_xlabel("Fraud Probability")
    ax.set_ylabel("Count")
    ax.legend()
    st.pyplot(fig)

with col_right:
    st.subheader("Velocity Score Over Time")
    fig2, ax2 = plt.subplots()
    ax2.plot(df['created_at'], df['velocity_score'], marker='o', color='steelblue')
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Velocity Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig2)