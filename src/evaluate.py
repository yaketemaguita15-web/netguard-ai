import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from preprocess import load_data

bundle = joblib.load("models/netguard.joblib")
model, features, classes = bundle["model"], bundle["features"], bundle["classes"]

df = load_data()
X = df[features]
y = df["Label"].map({c: i for i, c in enumerate(classes)})
_, X_te, _, y_te = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)   # même découpage que train.py

pred = model.predict(X_te)
b = classes.index("BENIGN")

cm = confusion_matrix(y_te, pred)
fpr = (cm[b].sum() - cm[b, b]) / cm[b].sum()
attacks = (y_te.values != b)
detection = (pred[attacks] != b).mean()
print(f"Taux de fausses alertes (FPR) : {100*fpr:.3f} %")
print(f"Taux de détection des attaques : {100*detection:.2f} %")

os.makedirs("docs", exist_ok=True)
cmn = confusion_matrix(y_te, pred, normalize="true")
ConfusionMatrixDisplay(cmn, display_labels=classes).plot(
    xticks_rotation=45, cmap="Blues", values_format=".2f")
plt.title("Matrice de confusion normalisée")
plt.tight_layout()
plt.savefig("docs/confusion_matrix.png", dpi=150)
plt.close()

imp = pd.Series(model.feature_importances_, index=features).nlargest(10)
imp.sort_values().plot.barh(figsize=(8, 5))
plt.title("Top 10 des caractéristiques les plus importantes")
plt.tight_layout()
plt.savefig("docs/feature_importance.png", dpi=150)
plt.close()

# Petit échantillon de démonstration pour le dashboard
os.makedirs("samples", exist_ok=True)
demo = X_te.copy()
demo["Label"] = [classes[i] for i in y_te]
demo = pd.concat([
    demo[demo.Label == "BENIGN"].sample(700, random_state=1),
    demo[demo.Label != "BENIGN"].groupby("Label").head(100),
]).sample(frac=1, random_state=1)
demo.to_csv("samples/demo_flows.csv", index=False)
print("Fichiers créés : docs/*.png et samples/demo_flows.csv", demo.shape)