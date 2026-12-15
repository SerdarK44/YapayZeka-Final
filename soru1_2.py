# -*- coding: utf-8 -*-
"""
Yapay Zeka Final - Soru 1 ve 2
Kullanim:  python soru1_2.py <ogrenci_no_son4> [veri_dosyasi.csv]
"""
import sys, os, glob, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)

# ---------------------------------------------------------------- parametreler
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4230
SEED = n
if len(sys.argv) > 2:
    path = sys.argv[2]
else:
    cands = glob.glob(os.path.join(ROOT, "*ancrea*.csv")) or glob.glob(os.path.join(ROOT, "*.csv")) \
            or glob.glob(os.path.join(ROOT, "*.crdownload"))
    path = cands[0]
print(f"n = {n}, seed = {SEED}, veri = {os.path.basename(path)}")

# ---------------------------------------------------------------- veri / orneklem
df = pd.read_csv(path)
df = df.dropna(subset=["Cancer_Stage"])            # (yarim inmis son satir vb. icin)
N_total = len(df)
k = 10 * n
if k >= N_total:
    sample = df.copy()
    print(f"10n = {k} >= satir sayisi {N_total}  -> verinin tamami kullanildi")
else:
    sample = df.sample(n=k, random_state=SEED)
    print(f"Toplam {N_total} satirdan 10n = {k} gozlem secildi (seed={SEED})")

X = sample.drop(columns=["Patient_ID", "Cancer_Stage"], errors="ignore").apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())
le = LabelEncoder()
y = le.fit_transform(sample["Cancer_Stage"].astype(str))
classes = list(le.classes_)
feat = list(X.columns)
print("Siniflar ve frekanslar:", dict(zip(classes, np.bincount(y))))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)

# ---------------------------------------------------------------- modeller
models = {
    "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
    "ANN (MLP)": make_pipeline(StandardScaler(),
                               MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                                             alpha=1e-3, max_iter=400, early_stopping=True,
                                             random_state=SEED)),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                             colsample_bytree=0.8, eval_metric="mlogloss", n_jobs=-1,
                             random_state=SEED),
}


def g_mean(y_true, y_pred):
    r = recall_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)
    return float(np.prod(r) ** (1 / len(r)))


rows, cms, fitted = [], {}, {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    cm = confusion_matrix(yte, p, labels=range(len(classes)))
    FP = cm.sum(axis=0) - np.diag(cm)          # sinif bazinda
    FN = cm.sum(axis=1) - np.diag(cm)
    rows.append({
        "Model": name,
        "ACC": accuracy_score(yte, p),
        "F-Score (macro)": f1_score(yte, p, average="macro"),
        "F-Score (weighted)": f1_score(yte, p, average="weighted"),
        "G-Mean": g_mean(yte, p),
        "FP (toplam)": int(FP.sum()),
        "FN (toplam)": int(FN.sum()),
    })
    cms[name] = {"cm": cm.tolist(),
                 "FP_sinif": dict(zip(classes, FP.astype(int).tolist())),
                 "FN_sinif": dict(zip(classes, FN.astype(int).tolist())),
                 "Recall_sinif": dict(zip(classes, (np.diag(cm) / cm.sum(axis=1)).round(4).tolist()))}
    fitted[name] = m
    print(f"{name:14s} ACC={rows[-1]['ACC']:.4f}  F1m={rows[-1]['F-Score (macro)']:.4f}  "
          f"G={rows[-1]['G-Mean']:.4f}  FP={FP.sum()}  FN={FN.sum()}")

# karisiklik matrisleri: renk = satir yuzdesi (sinif recall'u), yazi = gozlem sayisi
short = [c.replace("Stage ", "S-").replace("High Risk", "H.Risk") for c in classes]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (name, v) in zip(axs, cms.items()):
    cm = np.array(v["cm"]); pct = cm / cm.sum(axis=1, keepdims=True) * 100
    im = ax.imshow(pct, cmap="YlGnBu", vmin=0, vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n%{pct[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if pct[i, j] > 60 else "black")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(short, fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(short, fontsize=8)
    ax.set_xlabel("Tahmin edilen"); ax.set_title(name)
axs[0].set_ylabel("Gercek sinif")
fig.colorbar(im, ax=axs, fraction=0.015, label="satir yuzdesi (%)")
plt.savefig(os.path.join(OUT, "soru1_karisiklik.png"), dpi=150, bbox_inches="tight"); plt.close()

res = pd.DataFrame(rows).set_index("Model")
res.to_csv(os.path.join(OUT, "soru1_performans.csv"), float_format="%.4f")
# en iyi: once G-Mean (dengesiz siniflara duyarli), esitlikte ACC
best = res.sort_values(["G-Mean", "F-Score (macro)", "ACC"], ascending=False).index[0]
print("\nEN IYI MODEL:", best)
print(res.round(4).to_string())

# ---------------------------------------------------------------- Soru 2: SHAP
import shap
bm = fitted[best]
rng = np.random.RandomState(SEED)
idx = rng.choice(len(Xte), size=min(300, len(Xte)), replace=False)
Xs = Xte.iloc[idx]
if best == "ANN (MLP)":
    bg = shap.sample(Xtr, 100, random_state=SEED)
    expl = shap.Explainer(bm.predict_proba, bg)
    sv = expl(Xs.iloc[:150]).values              # (n, p, K)
    Xshap = Xs.iloc[:150]
elif best == "XGBoost":
    # XGBoost'un yerlesik TreeSHAP'i (shap paketi xgboost 3.x base_score formatini okuyamiyor)
    import xgboost as xgb
    sv = bm.get_booster().predict(xgb.DMatrix(Xs), pred_contribs=True)  # (n, K, p+1)
    sv = sv[..., :-1]                                                    # bias sutununu at
    sv = np.transpose(sv, (0, 2, 1))                                     # (n, p, K)
    Xshap = Xs
else:
    expl = shap.TreeExplainer(bm)
    sv = expl.shap_values(Xs)
    Xshap = Xs
sv = np.array(sv)
if sv.ndim == 3 and sv.shape[0] == len(classes) and sv.shape[1] == len(Xshap):  # eski format (K, n, p)
    sv = np.transpose(sv, (1, 2, 0))
imp_shap = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
shap_df = pd.Series(imp_shap, index=feat).sort_values(ascending=False)
shap_df.to_csv(os.path.join(OUT, "soru2_shap_onem.csv"), header=["mean|SHAP|"])

plt.figure(figsize=(7, 6))
shap_df.head(15)[::-1].plot.barh(color="#3b6ea5")
plt.title(f"SHAP - en onemli 15 degisken ({best})")
plt.xlabel("ortalama |SHAP| (siniflar uzerinden)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "soru2_shap.png"), dpi=150); plt.close()

# ---------------------------------------------------------------- Soru 2: LIME
from lime.lime_tabular import LimeTabularExplainer
lexp = LimeTabularExplainer(Xtr.values, feature_names=feat, class_names=classes,
                            discretize_continuous=True, random_state=SEED, mode="classification")
pf = (lambda a: bm.predict_proba(pd.DataFrame(a, columns=feat)))
lime_imp = np.zeros(len(feat))
n_lime = min(40, len(Xte))
for i in idx[:n_lime]:
    e = lexp.explain_instance(Xte.values[i], pf, num_features=15, top_labels=1, num_samples=2000)
    lab = e.available_labels()[0]
    for j, w in e.as_map()[lab]:
        lime_imp[j] += abs(w)
lime_df = pd.Series(lime_imp / n_lime, index=feat).sort_values(ascending=False)
lime_df.to_csv(os.path.join(OUT, "soru2_lime_onem.csv"), header=["mean|LIME w|"])

plt.figure(figsize=(7, 6))
lime_df.head(15)[::-1].plot.barh(color="#c0504d")
plt.title(f"LIME - en onemli 15 degisken ({best}, {n_lime} gozlem)")
plt.xlabel("ortalama |LIME agirligi|")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "soru2_lime.png"), dpi=150); plt.close()

# ek: modelin kendi onem degerleri (agac modelleri)
native = None
if hasattr(bm, "feature_importances_"):
    native = pd.Series(bm.feature_importances_, index=feat).sort_values(ascending=False)

common = [f for f in shap_df.head(10).index if f in set(lime_df.head(10).index)]
print("\nSHAP top10:", list(shap_df.head(10).index))
print("LIME top10:", list(lime_df.head(10).index))
print("Ortak:", common)

json.dump({
    "n": n, "seed": SEED, "N_total": N_total, "sample_size": len(sample),
    "train": len(Xtr), "test": len(Xte),
    "class_counts": dict(zip(classes, np.bincount(y).astype(int).tolist())),
    "results": res.reset_index().to_dict(orient="records"),
    "confusion": cms, "classes": classes, "best": best,
    "shap_top": shap_df.head(15).round(5).to_dict(),
    "lime_top": lime_df.head(15).round(5).to_dict(),
    "native_top": native.head(15).round(5).to_dict() if native is not None else None,
    "common_top10": common,
}, open(os.path.join(OUT, "soru1_2_sonuc.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nCiktilar:", OUT)
