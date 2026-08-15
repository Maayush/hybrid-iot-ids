import json
import asyncio
import pandas as pd
import streamlit as st
import websockets

st.set_page_config(page_title="Realtime IDS Monitor", page_icon="📡", layout="wide")
st.title("📡 Hybrid IoT IDS - Live Monitor")
st.markdown("Live simulated predictions from FastAPI WebSocket stream.")

API_WS_URL = "ws://127.0.0.1:8000/ws/live"

if "live_rows" not in st.session_state:
    st.session_state.live_rows = []

placeholder = st.empty()


async def stream_data():
    async with websockets.connect(API_WS_URL) as websocket:
        for _ in range(50):
            message = await websocket.recv()
            data = json.loads(message)
            st.session_state.live_rows.insert(0, data)
            st.session_state.live_rows = st.session_state.live_rows[:20]


start = st.button("Start Live Monitoring")

if start:
    try:
        asyncio.run(stream_data())
    except Exception as e:
        st.error(f"Could not connect to realtime API: {e}")

df = pd.DataFrame(st.session_state.live_rows)

if not df.empty:
    c1, c2 = st.columns(2)
    c1.metric("Detected Attacks", int((df["status"] == "ATTACK").sum()))
    c2.metric("Detected Benign", int((df["status"] == "BENIGN").sum()))

    st.markdown("### Live Prediction Stream")
    st.dataframe(df, use_container_width=True)
else:
    st.info("Click 'Start Live Monitoring' after starting the FastAPI server.")