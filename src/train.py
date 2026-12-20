import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from xgboost import XGBClassifier
from preprocess import load_data

df = load_data()
X = df.drop(columns=["Label"])
le = LabelEncoder()
y = le.fit_transform(df["Label"])

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

models = {
    "DecisionTree": DecisionTreeClassifier(max_depth=20, random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, max_depth=20, n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=150, max_depth=8, n_jobs=-1),
}

best_name, best_model, best_f1 = None, None, 0
for name, m in models.items():
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    print("=====", name)
    print(classification_report(y_te, pred, target_names=le.classes_))
    f1 = f1_score(y_te, pred, average="macro")
    if f1 > best_f1:
        best_name, best_model, best_f1 = name, m, f1

print("Meilleur modèle :", best_name, "| F1 macro =", round(best_f1, 4))

joblib.dump(
    {"model": best_model, "features": list(X.columns), "classes": list(le.classes_)},
    "models/netguard.joblib", compress=3)
print("Modèle sauvegardé dans models/netguard.joblib")