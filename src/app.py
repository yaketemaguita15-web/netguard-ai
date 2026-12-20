import json
import os

import numpy as np
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="NetGuard AI", page_icon="🛡️", layout="wide")
st.title("🛡️ NetGuard AI : Détection d'intrusions réseau")
st.caption("Analyse de flux réseau par Machine Learning (XGBoost)")

# Vérification de l'API
try:
    info = requests.get(f"{API_URL}/health", timeout=5).json()
    st.sidebar.success("API connectée")
    st.sidebar.write("Classes :", ", ".join(info["classes"]))
except Exception:
    st.sidebar.error("API injoignable : lance d'abord uvicorn")
    st.stop()

file = st.file_uploader("Charger un fichier CSV de flux réseau", type="csv")
if file:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan).dropna().head(5000)

    true_labels = df.pop("Label") if "Label" in df.columns else None

    payload = json.loads(df.to_json(orient="records"))
    r = requests.post(f"{API_URL}/predict", json=payload, timeout=120)
    res = pd.DataFrame(r.json())

    out = pd.concat([df.reset_index(drop=True), res], axis=1)
    n_attacks = int((res["prediction"] != "BENIGN").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Flux analysés", len(res))
    c2.metric("Flux suspects", n_attacks)
    c3.metric("Taux d'alerte", f"{100 * n_attacks / len(res):.1f} %")

    if n_attacks:
        st.error(f"⚠️ {n_attacks} flux malveillants détectés")
    else:
        st.success("✅ Trafic normal")

        st.subheader("Répartition des prédictions")
    counts = res["prediction"].value_counts()
    g1, g2 = st.columns(2)
    g1.caption("Tous les flux")
    g1.bar_chart(counts)
    g2.caption("Attaques uniquement")
    g2.bar_chart(counts.drop("BENIGN", errors="ignore"))

    st.subheader("Alertes (flux classés comme attaques)")
    alerts = out[out["prediction"] != "BENIGN"]
    cols = ["prediction", "confidence"] + [
        c for c in alerts.columns if c not in ("prediction", "confidence")
    ]
    st.dataframe(alerts[cols], use_container_width=True)

    if true_labels is not None:
        true = true_labels.reset_index(drop=True)
        acc = (true == res["prediction"]).mean()
        st.info(f"Le fichier contient les vraies étiquettes : concordance {100 * acc:.1f} %")
        st.subheader("Vraies classes vs classes prédites")
        st.dataframe(pd.crosstab(true.rename("Vraie classe"),
                                 res["prediction"].rename("Prédite")))