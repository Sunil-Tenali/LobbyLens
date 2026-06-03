"""Optional Streamlit dashboard placeholder for LobbyLens.

Run with:
    streamlit run app.py

The CLI in main.py is the primary supported interface. This file is intentionally
minimal so the project does not pretend to have a full dashboard before it is
implemented.
"""

from pathlib import Path

try:
    import pandas as pd
    import streamlit as st
except Exception as exc:  # pragma: no cover
    raise SystemExit("Install optional dashboard deps with: pip install streamlit pandas") from exc

st.set_page_config(page_title="LobbyLens Dashboard", layout="wide")
st.title("LobbyLens Visitor Analytics")
st.caption("Prototype dashboard for viewing structured event logs.")

log_path = Path("outputs/events.jsonl")
if not log_path.exists():
    st.warning("No events found yet. Run main.py first to generate outputs/events.jsonl.")
else:
    df = pd.read_json(log_path, lines=True)
    st.metric("Unique Visitors", df["visitor_id"].nunique())
    st.metric("Total Logged Events", len(df))
    st.dataframe(df, use_container_width=True)
