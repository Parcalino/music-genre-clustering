from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = pd.read_csv(BASE / "Spotify-2000.csv")
@st.cache_resource
def load_model():
    return joblib.load(BASE / "spotify_music_clustering_model.joblib")
model = load_model()
features = list(model.feature_names_in_)
st.set_page_config(page_title="Music Clustering", page_icon="🎵")
st.title("Music Clustering")
st.write("Sarki ozelliklerini gir; K-Means ile benzer muzikal profile ata.")
with st.form("music"):
    cols = st.columns(2)
    row = {}
    for i, name in enumerate(features):
        with cols[i % 2]:
            row[name] = st.number_input(name, value=float(DATA[name].median()))
    submit = st.form_submit_button("Kumeyi bul", type="primary")
if submit:
    cluster = int(model.predict(pd.DataFrame([row], columns=features))[0])
    st.success(f"Sarki profili: Kume {cluster}")
    DATA["Cluster"] = model.predict(DATA[features])
    st.write("Bu kumedeki benzer sarkilardan ornekler:")
    st.dataframe(DATA.loc[DATA.Cluster == cluster, ["Title", "Artist", "Top Genre"]].head(8), use_container_width=True)
with st.expander("Kume dagilimi"):
    DATA["Cluster"] = model.predict(DATA[features])
    st.bar_chart(DATA["Cluster"].value_counts().sort_index())

