import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def group(label):
    l = str(label).lower()
    if l == "benign": return "BENIGN"
    if "dos" in l or "ddos" in l: return "DoS/DDoS"
    if "web attack" in l or "xss" in l or "sql" in l: return "Web Attack"
    if "patator" in l or "brute" in l: return "BruteForce"
    if "portscan" in l or "port scan" in l: return "PortScan"
    return "Autres"   # Bot, Infiltration, Heartbleed...

def load_data(path="data/raw/*.parquet", sample=500_000):
    files = glob.glob(path)
    if not files:
        raise FileNotFoundError("Aucun fichier .parquet dans data/raw")
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    df["Label"] = df["Label"].apply(group)
    if sample and len(df) > sample:
        df, _ = train_test_split(df, train_size=sample,
                                 stratify=df["Label"], random_state=42)
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df["Label"].value_counts())