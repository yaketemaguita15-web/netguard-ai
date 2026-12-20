# 🛡️ NetGuard AI : Système intelligent de détection d'intrusions réseau

Projet IA & Cybersécurité réalisé par YAKETE Maguita Dalila Royale, LRSI 3-1 / UCAO, 2026-2027.

## Problématique
Comment détecter automatiquement les activités malveillantes dans le trafic réseau à l'aide du Machine Learning ?

Le projet développe un IDS (Intrusion Detection System) capable de distinguer le trafic normal du trafic malveillant et de classifier plusieurs types d'attaques.

## Architecture
Flux réseau (CSV CICFlowMeter) → Prétraitement → Classification XGBoost → API FastAPI → Dashboard Streamlit

| Dimension | Technologies et méthodes |
|---|---|
| Dataset | CIC-IDS2017 (version nettoyée, Kaggle) |
| Réseaux | TCP/IP, analyse de flux (caractéristiques CICFlowMeter) |
| Modèles IA | Decision Tree, Random Forest, XGBoost |
| Évaluation | Precision, Recall, F1-score, taux de fausses alertes |
| Interface | Streamlit |
| Déploiement | API FastAPI (uvicorn) |

## Classes détectées
BENIGN, DoS/DDoS, BruteForce, PortScan, Web Attack, Autres (Bot, Infiltration, Heartbleed).

## Résultats
Échantillon de 500 000 flux, découpage 70 % entraînement / 30 % test.

| Modèle | F1 macro |
|---|---|
| Decision Tree | 0,90 |
| Random Forest | 0,92 |
| **XGBoost (retenu)** | **0,93** |

- Taux de détection des attaques : **99,65 %**
- Taux de fausses alertes : **0,057 %**
- Point faible : la classe « Autres » (F1 ≈ 0,71), très rare et proche du trafic normal.

![Matrice de confusion](docs/confusion_matrix.png)
![Caractéristiques importantes](docs/feature_importance.png)
![Dashboard](docs/dashboard.png)

## Installation (Windows)
```powershell
git clone https://github.com/yaketemaguita15-web/netguard-ai.git
cd netguard-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancer l'application
Terminal 1 (API) :
```powershell
uvicorn src.api:app --reload
```
Terminal 2 (dashboard) :
```powershell
streamlit run src\app.py
```
Ouvrir http://localhost:8501 et charger `samples/demo_flows.csv`.

## Réentraîner le modèle
Télécharger CIC-IDS2017 (version parquet, Kaggle), placer les fichiers dans `data/raw/`, puis :
```powershell
python src\train.py
python src\evaluate.py
```

## Limites et améliorations
- Dataset de 2017 et trafic généré en laboratoire.
- Classes rares mal détectées : pondération des classes ou SMOTE.
- Pistes : capture en temps réel (Wireshark / CICFlowMeter), conteneurisation Docker.

## Dashboard

![Vue d'ensemble](docs/dashboard.png)
![Répartition des prédictions](docs/dashboard_repartition.png)
![Vraies classes vs classes prédites](docs/dashboard_classes.png)