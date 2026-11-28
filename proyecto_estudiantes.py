# %% [markdown]
# # Rendimiento académico de estudiantes
# EDA, preprocesamiento, regresión (nota_final) y clasificación (aprobado)
#
# Ejecutar: `python proyecto_estudiantes.py` (las celdas `# %%` también funcionan en VS Code / Spyder / Jupyter)

# %%
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold,
                                     cross_validate, GridSearchCV)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              RandomForestClassifier, GradientBoostingClassifier)
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay,
                             PrecisionRecallDisplay, classification_report,
                             precision_recall_curve)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
SEED = 42
# Rutas relativas a la carpeta del script (el CSV debe estar junto a este archivo)
BASE = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(BASE, "dataset_estudiantes.csv")
FIG = os.path.join(BASE, "figuras") + os.sep
os.makedirs(FIG, exist_ok=True)

df = pd.read_csv(RUTA)

NUM = ["horas_estudio_semanal", "nota_anterior", "tasa_asistencia", "horas_sueno", "edad"]
CAT = ["nivel_dificultad", "tiene_tutor", "horario_estudio_preferido", "estilo_aprendizaje"]

# %% [markdown]
# ## 1. Análisis exploratorio

# %%
print("Dimensiones:", df.shape)
print("\nNulos (% por columna):")
print((df.isna().mean() * 100).round(1)[lambda s: s > 0])
print("\nDuplicados:", df.duplicated().sum())
print("\nBalance de clases (aprobado):")
print(df["aprobado"].value_counts(normalize=True).round(3))
print("\nCoherencia aprobado == (nota_final >= 60):",
      ((df["nota_final"] >= 60).astype(int) == df["aprobado"]).all())

# Distribuciones numéricas
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.ravel(), NUM + ["nota_final"]):
    sns.histplot(df[c], kde=True, ax=ax, color="#3b6ea5")
    ax.set_title(f"{c}  (sesgo={df[c].skew():.2f})")
plt.tight_layout(); plt.savefig(FIG + "01_distribuciones.png", dpi=110); plt.close()

# Categóricas vs. nota_final y tasa de aprobados
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for j, c in enumerate(CAT):
    orden = df[c].value_counts().index
    sns.boxplot(data=df, x=c, y="nota_final", order=orden, ax=axes[0, j], color="#8fb9e0")
    axes[0, j].set_title(f"nota_final por {c}"); axes[0, j].tick_params(axis="x", rotation=20)
    (df.groupby(c)["aprobado"].mean().loc[orden] * 100).plot.bar(ax=axes[1, j], color="#e0a458")
    axes[1, j].set_title(f"% aprobados por {c}"); axes[1, j].set_ylim(60, 100)
    axes[1, j].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIG + "02_categoricas.png", dpi=110); plt.close()

# Correlaciones
plt.figure(figsize=(8, 6))
sns.heatmap(df[NUM + ["nota_final", "aprobado"]].corr(), annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, vmin=-1, vmax=1)
plt.title("Matriz de correlación (Pearson)")
plt.tight_layout(); plt.savefig(FIG + "03_correlaciones.png", dpi=110); plt.close()

# Relaciones con nota_final
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, c in zip(axes, ["horas_estudio_semanal", "nota_anterior", "tasa_asistencia"]):
    sns.regplot(data=df, x=c, y="nota_final", ax=ax, scatter_kws={"alpha": .25, "s": 14},
                line_kws={"color": "crimson"})
    ax.set_title(f"nota_final vs {c}")
plt.tight_layout(); plt.savefig(FIG + "04_dispersion.png", dpi=110); plt.close()

# Outliers y valores en el límite del rango
print("\nOutliers (regla 1.5·IQR):")
for c in NUM + ["nota_final"]:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    print(f"  {c:24s} {((df[c] < q1 - 1.5*i) | (df[c] > q3 + 1.5*i)).sum()}")
print("\nValores topados: horas_estudio==1:", (df.horas_estudio_semanal == 1).sum(),
      "| tasa_asistencia==100:", (df.tasa_asistencia == 100).sum())

# Contrastes de hipótesis
print("\nContrastes estadísticos:")
t = stats.ttest_ind(df.loc[df.tiene_tutor == "Sí", "nota_final"],
                    df.loc[df.tiene_tutor == "No", "nota_final"], equal_var=False)
print(f"  tiene_tutor -> nota_final (t de Welch): t={t.statistic:.2f}, p={t.pvalue:.2e}")
for c in ["nivel_dificultad", "horario_estudio_preferido", "estilo_aprendizaje"]:
    grupos = [g["nota_final"].values for _, g in df.dropna(subset=[c]).groupby(c)]
    f = stats.f_oneway(*grupos)
    print(f"  {c} -> nota_final (ANOVA): F={f.statistic:.2f}, p={f.pvalue:.3f}")
# Mecanismo de los nulos (¿dependen del resultado?)
for c in ["horas_sueno", "horario_estudio_preferido", "estilo_aprendizaje"]:
    m = df[c].isna()
    t = stats.ttest_ind(df.loc[m, "nota_final"], df.loc[~m, "nota_final"], equal_var=False)
    print(f"  nulo en {c} vs nota_final: p={t.pvalue:.3f}")

# %% [markdown]
# ## 2. Preprocesamiento
# - Imputación **dentro del pipeline** (ajustada solo con el train → sin fuga de datos).
# - Numéricas: mediana + indicador de nulo (horas_sueno) + estandarización.
# - Categóricas: los nulos se conservan como categoría `"Desconocido"` + one-hot.
# - Outliers: se mantienen (son valores plausibles / topes naturales del rango).
# - `nota_final` NO se usa como predictor en clasificación (aprobado se deriva de ella).

# %%
def crear_preprocesador():
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Desconocido")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    return ColumnTransformer([("num", num_pipe, NUM), ("cat", cat_pipe, CAT)])

X = df[NUM + CAT]
y_reg = df["nota_final"]
y_clf = df["aprobado"]

# Un único split estratificado por la clase para que ambas tareas compartan test
X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
    X, y_reg, y_clf, test_size=0.20, random_state=SEED, stratify=y_clf)
print(f"Train: {X_tr.shape}  Test: {X_te.shape}")
print("Aprobados train/test:", yc_tr.mean().round(3), yc_te.mean().round(3))

# %% [markdown]
# ## 3. Regresión: predecir `nota_final`

# %%
modelos_reg = {
    "Baseline (media)": DummyRegressor(),
    "Regresión lineal": LinearRegression(),
    "Ridge": Ridge(alpha=10),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                           random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
}
cv_reg = KFold(5, shuffle=True, random_state=SEED)
scoring_reg = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}

filas = []
for nombre, m in modelos_reg.items():
    pipe = Pipeline([("prep", crear_preprocesador()), ("m", m)])
    r = cross_validate(pipe, X_tr, yr_tr, cv=cv_reg, scoring=scoring_reg)
    filas.append({"modelo": nombre,
                  "MAE": -r["test_MAE"].mean(), "RMSE": -r["test_RMSE"].mean(),
                  "R2": r["test_R2"].mean(), "R2_std": r["test_R2"].std()})
res_reg = pd.DataFrame(filas).set_index("modelo").round(3)
print("\nValidación cruzada (5-fold) en train:\n", res_reg)

# Ajuste de hiperparámetros del mejor candidato no lineal
pipe_gb = Pipeline([("prep", crear_preprocesador()),
                    ("m", GradientBoostingRegressor(random_state=SEED))])
grid_gb = {"m__n_estimators": [100, 200, 300], "m__learning_rate": [0.02, 0.05, 0.1],
           "m__max_depth": [2, 3], "m__subsample": [0.8, 1.0]}
gs_reg = GridSearchCV(pipe_gb, grid_gb, cv=cv_reg, scoring="neg_root_mean_squared_error", n_jobs=-1)
gs_reg.fit(X_tr, yr_tr)
print("\nMejores hiperparámetros GB:", gs_reg.best_params_,
      "| RMSE CV:", round(-gs_reg.best_score_, 3))

# Candidatos finales evaluados en test (una sola vez)
finales_reg = {
    "Regresión lineal": Pipeline([("prep", crear_preprocesador()), ("m", LinearRegression())]).fit(X_tr, yr_tr),
    "Gradient Boosting (tuneado)": gs_reg.best_estimator_,
}
filas = []
for nombre, p in finales_reg.items():
    pred = p.predict(X_te)
    filas.append({"modelo": nombre, "MAE": mean_absolute_error(yr_te, pred),
                  "RMSE": np.sqrt(mean_squared_error(yr_te, pred)), "R2": r2_score(yr_te, pred)})
test_reg = pd.DataFrame(filas).set_index("modelo").round(3)
print("\nResultados en TEST:\n", test_reg)

# Modelo final: el de menor RMSE en CV (criterio decidido sin mirar test)
cv_lin = -cross_validate(finales_reg["Regresión lineal"], X_tr, yr_tr, cv=cv_reg,
                         scoring="neg_root_mean_squared_error")["test_score"].mean()
mejor_reg_nombre = "Gradient Boosting (tuneado)" if -gs_reg.best_score_ < cv_lin else "Regresión lineal"
mejor_reg = finales_reg[mejor_reg_nombre]
pred_te = mejor_reg.predict(X_te)
resid = yr_te - pred_te
print(f"\nModelo de regresión elegido: {mejor_reg_nombre}")
print("Shapiro-Wilk sobre residuos: p =", round(stats.shapiro(resid).pvalue, 3))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
axes[0].scatter(yr_te, pred_te, alpha=.5, s=18)
lim = [yr_te.min() - 2, yr_te.max() + 2]; axes[0].plot(lim, lim, "r--")
axes[0].set(xlabel="Real", ylabel="Predicho", title=f"Real vs predicho ({mejor_reg_nombre})")
axes[1].scatter(pred_te, resid, alpha=.5, s=18); axes[1].axhline(0, color="r", ls="--")
axes[1].set(xlabel="Predicho", ylabel="Residuo", title="Residuos vs predicho")
stats.probplot(resid, plot=axes[2]); axes[2].set_title("QQ-plot de residuos")
plt.tight_layout(); plt.savefig(FIG + "05_regresion_diagnostico.png", dpi=110); plt.close()

# Importancia por permutación
pi = permutation_importance(mejor_reg, X_te, yr_te, n_repeats=20, random_state=SEED,
                            scoring="neg_root_mean_squared_error")
imp_reg = pd.Series(pi.importances_mean, index=X.columns).sort_values()
plt.figure(figsize=(8, 5)); imp_reg.plot.barh(color="#3b6ea5")
plt.xlabel("Aumento del RMSE al permutar"); plt.title("Importancia de variables (regresión)")
plt.tight_layout(); plt.savefig(FIG + "06_regresion_importancia.png", dpi=110); plt.close()
print("\nImportancia (regresión):\n", imp_reg.sort_values(ascending=False).round(3))

# %% [markdown]
# ## 4. Clasificación: predecir `aprobado`
# Clase minoritaria (suspensos) ≈ 10 %: la *accuracy* es engañosa (el baseline ya
# acierta ~90 %), así que se evalúa con recall/precisión/F1 de la clase 0, ROC-AUC y PR-AUC
# **de suspensos**. Se usa `class_weight="balanced"` y CV estratificada.

# %%
modelos_clf = {
    "Baseline (mayoritaria)": DummyClassifier(strategy="most_frequent"),
    "Reg. logística": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}
cv_clf = StratifiedKFold(5, shuffle=True, random_state=SEED)
# Se mide la clase 0 (suspenso) como "positiva" invirtiendo la etiqueta
y_susp_tr = 1 - yc_tr
y_susp_te = 1 - yc_te

scoring_clf = {"ROC_AUC": "roc_auc", "PR_AUC": "average_precision",
               "F1_susp": "f1", "Recall_susp": "recall", "Prec_susp": "precision"}
filas = []
for nombre, m in modelos_clf.items():
    pipe = Pipeline([("prep", crear_preprocesador()), ("m", m)])
    r = cross_validate(pipe, X_tr, y_susp_tr, cv=cv_clf, scoring=scoring_clf)
    filas.append({"modelo": nombre, **{k: r[f"test_{k}"].mean() for k in scoring_clf}})
res_clf = pd.DataFrame(filas).set_index("modelo").round(3)
print("Validación cruzada estratificada (5-fold), clase positiva = SUSPENSO:\n", res_clf)

pipe_lr = Pipeline([("prep", crear_preprocesador()),
                    ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])
grid_lr = {"m__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}
gs_clf = GridSearchCV(pipe_lr, grid_lr, cv=cv_clf, scoring="average_precision", n_jobs=-1)
gs_clf.fit(X_tr, y_susp_tr)
print("\nMejor C regresión logística:", gs_clf.best_params_, "| PR-AUC CV:", round(gs_clf.best_score_, 3))

pipe_gbc = Pipeline([("prep", crear_preprocesador()),
                     ("m", GradientBoostingClassifier(random_state=SEED))])
grid_gbc = {"m__n_estimators": [100, 200], "m__learning_rate": [0.03, 0.1],
            "m__max_depth": [2, 3], "m__subsample": [0.8, 1.0]}
gs_gbc = GridSearchCV(pipe_gbc, grid_gbc, cv=cv_clf, scoring="average_precision", n_jobs=-1)
gs_gbc.fit(X_tr, y_susp_tr)
print("Mejor GB clasificador:", gs_gbc.best_params_, "| PR-AUC CV:", round(gs_gbc.best_score_, 3))

# Selección por PR-AUC en CV (sin mirar test)
if gs_clf.best_score_ >= gs_gbc.best_score_:
    mejor_clf, mejor_clf_nombre = gs_clf.best_estimator_, "Regresión logística (tuneada)"
else:
    mejor_clf, mejor_clf_nombre = gs_gbc.best_estimator_, "Gradient Boosting (tuneado)"
print("Modelo de clasificación elegido:", mejor_clf_nombre)

# Umbral de decisión elegido con predicciones out-of-fold sobre TRAIN (maximiza F1 de suspensos)
from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(mejor_clf, X_tr, y_susp_tr, cv=cv_clf, method="predict_proba")[:, 1]
p, r, th = precision_recall_curve(y_susp_tr, oof)
f1s = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
umbral = th[f1s.argmax()]
print(f"Umbral óptimo (F1 suspenso, OOF en train): {umbral:.3f}")

# Evaluación final en test
prob_te = mejor_clf.predict_proba(X_te)[:, 1]
res = {}
for nombre, u in {"umbral 0.50": 0.5, f"umbral óptimo ({umbral:.2f})": umbral}.items():
    pred = (prob_te >= u).astype(int)
    res[nombre] = {"Accuracy": accuracy_score(y_susp_te, pred),
                   "Precisión susp.": precision_score(y_susp_te, pred, zero_division=0),
                   "Recall susp.": recall_score(y_susp_te, pred),
                   "F1 susp.": f1_score(y_susp_te, pred)}
res["(baseline)"] = {"Accuracy": 1 - y_susp_te.mean(), "Precisión susp.": 0.0,
                     "Recall susp.": 0.0, "F1 susp.": 0.0}
test_clf = pd.DataFrame(res).T.round(3)
print("\nResultados en TEST:\n", test_clf)
print("ROC-AUC test:", round(roc_auc_score(y_susp_te, prob_te), 3),
      "| PR-AUC test:", round(average_precision_score(y_susp_te, prob_te), 3))

pred_final = (prob_te >= umbral).astype(int)
print("\n", classification_report(y_susp_te, pred_final, target_names=["Aprobado", "Suspenso"], digits=3))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
ConfusionMatrixDisplay(confusion_matrix(y_susp_te, pred_final),
                       display_labels=["Aprobado", "Suspenso"]).plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title(f"Matriz de confusión (umbral {umbral:.2f})")
RocCurveDisplay.from_predictions(y_susp_te, prob_te, ax=axes[1]); axes[1].set_title("Curva ROC")
PrecisionRecallDisplay.from_predictions(y_susp_te, prob_te, ax=axes[2]); axes[2].set_title("Curva Precisión-Recall")
axes[2].axhline(y_susp_te.mean(), color="gray", ls="--", label="azar")
plt.tight_layout(); plt.savefig(FIG + "07_clasificacion_evaluacion.png", dpi=110); plt.close()

pi = permutation_importance(mejor_clf, X_te, y_susp_te, n_repeats=20, random_state=SEED,
                            scoring="average_precision")
imp_clf = pd.Series(pi.importances_mean, index=X.columns).sort_values()
plt.figure(figsize=(8, 5)); imp_clf.plot.barh(color="#c0504d")
plt.xlabel("Caída de PR-AUC al permutar"); plt.title("Importancia de variables (clasificación)")
plt.tight_layout(); plt.savefig(FIG + "08_clasificacion_importancia.png", dpi=110); plt.close()
print("\nImportancia (clasificación):\n", imp_clf.sort_values(ascending=False).round(3))

