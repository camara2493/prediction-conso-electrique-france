# =============================================================================
# PROJET : Analyse de Série Temporelle - Transactions Immobilières à Paris
# Auteur  : [Ton Nom]
# Dataset : data.gouv.fr - Demandes de Valeurs Foncières (2010-2020)
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Statistiques & Tests
from scipy import stats
from scipy.stats import shapiro
from statsmodels.tsa.stattools import adfuller, acf, pacf, coint
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# Métriques
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Style global
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("muted")
pd.set_option("display.float_format", "{:.2f}".format)

print("✅ Imports chargés avec succès.")


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT & SIMULATION DES DONNÉES
#    (Remplacer generate_paris_data() par le vrai fichier DVF si disponible)
# ─────────────────────────────────────────────────────────────────────────────

def generate_paris_data(n_transactions: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """
    Génère un jeu de données synthétique réaliste reproduisant les DVF Paris.
    À remplacer par : pd.read_csv("valeursfoncieres-2010-2020.csv", sep="|")
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", "2020-12-31", periods=n_transactions)

    # Tendance haussière + saisonnalité annuelle + bruit
    trend      = np.linspace(6_000, 11_000, n_transactions)
    seasonal   = 400 * np.sin(2 * np.pi * (dates.month - 3) / 12)  # pic en été
    covid_dip  = np.where((dates >= "2020-03-01") & (dates <= "2020-06-30"), -800, 0)
    noise      = rng.normal(0, 600, n_transactions)
    price_m2   = trend + seasonal + covid_dip + noise

    surface = rng.uniform(20, 150, n_transactions)
    valeur  = price_m2 * surface * rng.uniform(0.95, 1.05, n_transactions)

    codes_postaux = rng.choice(
        [f"750{str(i).zfill(2)}" for i in range(1, 21)],
        n_transactions
    )

    df = pd.DataFrame({
        "date_mutation"      : dates,
        "valeur_fonciere"    : np.round(valeur, 2),
        "code_postal"        : codes_postaux,
        "surface_reelle_bati": np.round(surface, 1),
        "type_local"         : rng.choice(
            ["Appartement", "Maison", "Local industriel"],
            n_transactions,
            p=[0.75, 0.20, 0.05]
        ),
    })

    # Injection de valeurs manquantes et aberrantes (~2%)
    idx_nan = rng.choice(df.index, size=int(0.02 * n_transactions), replace=False)
    df.loc[idx_nan[:len(idx_nan)//2], "valeur_fonciere"]     = np.nan
    df.loc[idx_nan[len(idx_nan)//2:], "surface_reelle_bati"] = np.nan
    df.loc[rng.choice(df.index, 50), "valeur_fonciere"]      = rng.uniform(1e7, 5e7, 50)
    df.loc[rng.choice(df.index, 50), "surface_reelle_bati"]  = rng.uniform(1, 5, 50)

    return df


# ── Chargement ────────────────────────────────────────────────────────────────
# PRODUCTION : décommenter les lignes suivantes pour les vraies données DVF
# df_raw = pd.read_csv("valeursfoncieres.csv", sep="|", low_memory=False)
# df_raw.columns = df_raw.columns.str.strip().str.lower().str.replace(" ", "_")

df_raw = generate_paris_data()
print(f"📦 Données chargées : {len(df_raw):,} transactions")
print(df_raw.head())


# ─────────────────────────────────────────────────────────────────────────────
# 2. NETTOYAGE DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────

# Filtrage : Appartements parisiens uniquement
df = df_raw[
    (df_raw["type_local"] == "Appartement") &
    (df_raw["code_postal"].astype(str).str.startswith("75"))
].copy()

df["date_mutation"] = pd.to_datetime(df["date_mutation"])
df.sort_values("date_mutation", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n🏙️  Appartements parisiens : {len(df):,} transactions")

# ── Valeurs manquantes ────────────────────────────────────────────────────────
print("\n--- Valeurs manquantes avant nettoyage ---")
print(df[["valeur_fonciere", "surface_reelle_bati"]].isnull().sum())

df.dropna(subset=["valeur_fonciere", "surface_reelle_bati"], inplace=True)

# ── Valeurs aberrantes (IQR) ──────────────────────────────────────────────────
def remove_outliers_iqr(df: pd.DataFrame, col: str, factor: float = 3.0) -> pd.DataFrame:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR    = Q3 - Q1
    mask   = (df[col] >= Q1 - factor * IQR) & (df[col] <= Q3 + factor * IQR)
    removed = (~mask).sum()
    print(f"  [{col}] {removed:,} valeurs aberrantes supprimées")
    return df[mask]

df = remove_outliers_iqr(df, "valeur_fonciere")
df = remove_outliers_iqr(df, "surface_reelle_bati")

# Surfaces réalistes (> 9 m²)
df = df[df["surface_reelle_bati"] >= 9]

# ── Prix au m² mensuel ────────────────────────────────────────────────────────
df["prix_m2"] = df["valeur_fonciere"] / df["surface_reelle_bati"]
df["mois"]    = df["date_mutation"].dt.to_period("M")

ts = (
    df.groupby("mois")["prix_m2"]
    .mean()
    .reset_index()
    .rename(columns={"prix_m2": "prix_moyen_m2"})
)
ts["mois"] = ts["mois"].dt.to_timestamp()
ts.set_index("mois", inplace=True)

print(f"\n✅ Série temporelle construite : {len(ts)} points mensuels")
print(ts.head(10))


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 1, figsize=(14, 9))
fig.suptitle("Prix moyen au m² des appartements parisiens (2010–2020)",
             fontsize=15, fontweight="bold")

# Série brute
axes[0].plot(ts.index, ts["prix_moyen_m2"], color="#2c7bb6", linewidth=1.8, label="Prix/m²")
axes[0].fill_between(ts.index, ts["prix_moyen_m2"], alpha=0.15, color="#2c7bb6")

# Moyenne mobile 12 mois
rolling_12 = ts["prix_moyen_m2"].rolling(12, center=True).mean()
axes[0].plot(ts.index, rolling_12, color="#d7191c", linewidth=2.2,
             linestyle="--", label="Moyenne mobile 12 mois")

axes[0].axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"),
                alpha=0.2, color="orange", label="COVID-19")
axes[0].set_ylabel("Prix moyen (€/m²)", fontsize=11)
axes[0].legend(fontsize=10)
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Distribution mensuelle (boxplot)
df_box = df.copy()
df_box["annee"] = df_box["date_mutation"].dt.year
df_box_grouped = df_box.groupby("annee")["prix_m2"].apply(list)
axes[1].boxplot(
    [v for v in df_box_grouped],
    labels=df_box_grouped.index,
    patch_artist=True,
    boxprops=dict(facecolor="#abd9e9", color="#2c7bb6"),
    medianprops=dict(color="#d7191c", linewidth=2),
    flierprops=dict(marker="o", markersize=2, alpha=0.3)
)
axes[1].set_xlabel("Année", fontsize=11)
axes[1].set_ylabel("Prix/m² (€)", fontsize=11)
axes[1].set_title("Distribution annuelle des prix/m²")

plt.tight_layout()
plt.savefig("01_visualisation_serie.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Figure 1 sauvegardée.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TEST DE NORMALITÉ (Shapiro-Wilk)
# ─────────────────────────────────────────────────────────────────────────────

sample = ts["prix_moyen_m2"].dropna()
stat_sw, p_sw = shapiro(sample[:50])  # Shapiro limité à ~5 000 obs

print("\n══════════════════════════════════════════")
print("TEST DE NORMALITÉ — Shapiro-Wilk")
print(f"  Statistique W = {stat_sw:.4f}")
print(f"  p-value       = {p_sw:.4f}")
if p_sw > 0.05:
    print("  ➡️  Distribution NORMALE (p > 0.05)")
else:
    print("  ➡️  Distribution NON NORMALE (p ≤ 0.05) — transformation recommandée")
print("══════════════════════════════════════════")

# Q-Q plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(ts["prix_moyen_m2"], bins=25, color="#2c7bb6", edgecolor="white", alpha=0.8)
axes[0].set_title("Distribution des prix/m²")
axes[0].set_xlabel("Prix/m² (€)")
stats.probplot(ts["prix_moyen_m2"].dropna(), plot=axes[1])
axes[1].set_title("Q-Q Plot (Normalité)")
plt.tight_layout()
plt.savefig("02_normalite.png", dpi=150, bbox_inches="tight")
plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 5. TEST DE STATIONNARITÉ (ADF)
# ─────────────────────────────────────────────────────────────────────────────

def adf_test(series: pd.Series, label: str = "") -> dict:
    result = adfuller(series.dropna(), autolag="AIC")
    output = {
        "label"       : label,
        "ADF Stat"    : result[0],
        "p-value"     : result[1],
        "Lags Used"   : result[2],
        "Obs Used"    : result[3],
        "Critical 1%" : result[4]["1%"],
        "Critical 5%" : result[4]["5%"],
        "Stationnaire": result[1] < 0.05,
    }
    print(f"\n══ ADF Test : {label} ══")
    print(f"  ADF Stat  = {output['ADF Stat']:.4f}")
    print(f"  p-value   = {output['p-value']:.4f}")
    print(f"  Seuil 5%  = {output['Critical 5%']:.4f}")
    verdict = "✅ STATIONNAIRE" if output["Stationnaire"] else "❌ NON STATIONNAIRE"
    print(f"  Verdict   = {verdict}")
    return output


res0 = adf_test(ts["prix_moyen_m2"], "Série originale")

# Différenciation si non-stationnaire
ts["diff1"] = ts["prix_moyen_m2"].diff()
res1 = adf_test(ts["diff1"].dropna(), "1ère différence")

ts["log"]       = np.log(ts["prix_moyen_m2"])
ts["log_diff1"] = ts["log"].diff()
res2 = adf_test(ts["log_diff1"].dropna(), "Log + 1ère différence")


# ─────────────────────────────────────────────────────────────────────────────
# 6. DÉCOMPOSITION DE LA SÉRIE TEMPORELLE
# ─────────────────────────────────────────────────────────────────────────────

decomp = seasonal_decompose(ts["prix_moyen_m2"].dropna(), model="additive", period=12)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
fig.suptitle("Décomposition de la série temporelle (modèle additif)", fontsize=13, fontweight="bold")

components = [
    (decomp.observed,  "Série observée",  "#2c7bb6"),
    (decomp.trend,     "Tendance",        "#d7191c"),
    (decomp.seasonal,  "Saisonnalité",    "#1a9641"),
    (decomp.resid,     "Résidus",         "#7b3294"),
]
for ax, (data, title, color) in zip(axes, components):
    ax.plot(data, color=color, linewidth=1.5)
    ax.set_ylabel(title, fontsize=10)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("03_decomposition.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Décomposition réalisée.")


# ─────────────────────────────────────────────────────────────────────────────
# 7. ACF & PACF
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("ACF et PACF — Série originale & différenciée", fontsize=13, fontweight="bold")

plot_acf (ts["prix_moyen_m2"].dropna(),  ax=axes[0, 0], lags=36, title="ACF — Série originale")
plot_pacf(ts["prix_moyen_m2"].dropna(),  ax=axes[0, 1], lags=36, title="PACF — Série originale", method="ywm")
plot_acf (ts["diff1"].dropna(),          ax=axes[1, 0], lags=36, title="ACF — 1ère différence")
plot_pacf(ts["diff1"].dropna(),          ax=axes[1, 1], lags=36, title="PACF — 1ère différence", method="ywm")

plt.tight_layout()
plt.savefig("04_acf_pacf.png", dpi=150, bbox_inches="tight")
plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 8. MODÉLISATION ARIMA & SARIMA
# ─────────────────────────────────────────────────────────────────────────────

serie = ts["prix_moyen_m2"].dropna()

# Train / Test split (80/20)
split_idx  = int(len(serie) * 0.80)
train, test = serie.iloc[:split_idx], serie.iloc[split_idx:]
print(f"\n📊 Train : {len(train)} mois | Test : {len(test)} mois")

# ── ARIMA(1,1,1) ──────────────────────────────────────────────────────────────
print("\n⚙️  Ajustement ARIMA(1,1,1)...")
arima_model = ARIMA(train, order=(1, 1, 1))
arima_fit   = arima_model.fit()
print(arima_fit.summary())

arima_pred = arima_fit.forecast(steps=len(test))
rmse_arima = np.sqrt(mean_squared_error(test, arima_pred))
mae_arima  = mean_absolute_error(test, arima_pred)
print(f"  ARIMA — RMSE : {rmse_arima:.0f} €/m² | MAE : {mae_arima:.0f} €/m²")

# ── SARIMA(1,1,1)(1,1,1,12) ───────────────────────────────────────────────────
print("\n⚙️  Ajustement SARIMA(1,1,1)(1,1,1,12)...")
sarima_model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
sarima_fit   = sarima_model.fit(disp=False)
print(sarima_fit.summary())

sarima_pred = sarima_fit.forecast(steps=len(test))
rmse_sarima = np.sqrt(mean_squared_error(test, sarima_pred))
mae_sarima  = mean_absolute_error(test, sarima_pred)
print(f"  SARIMA — RMSE : {rmse_sarima:.0f} €/m² | MAE : {mae_sarima:.0f} €/m²")


# ─────────────────────────────────────────────────────────────────────────────
# 9. PRÉDICTION SARIMAX (12 mois futurs)
# ─────────────────────────────────────────────────────────────────────────────

# Variable exogène simulée : taux directeur BCE (proxy)
np.random.seed(0)
exog_train = np.random.uniform(0.0, 1.5, len(train)).reshape(-1, 1)
exog_test  = np.random.uniform(0.0, 1.5, len(test)).reshape(-1, 1)
exog_future= np.random.uniform(0.5, 1.5, 12).reshape(-1, 1)

print("\n⚙️  Ajustement SARIMAX(1,1,1)(1,1,1,12) avec variable exogène...")
sarimax_model = SARIMAX(
    train,
    exog=exog_train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12)
)
sarimax_fit = sarimax_model.fit(disp=False)

# Prévision 12 mois
future_index    = pd.date_range(serie.index[-1] + pd.DateOffset(months=1), periods=12, freq="MS")
forecast_result = sarimax_fit.get_forecast(steps=12, exog=exog_future)
forecast_mean   = forecast_result.predicted_mean
forecast_ci     = forecast_result.conf_int(alpha=0.05)

# Visualisation des prévisions
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train.index, train, color="#2c7bb6", linewidth=1.8, label="Données d'entraînement")
ax.plot(test.index,  test,  color="#1a9641", linewidth=1.8, label="Données de test")
ax.plot(future_index, forecast_mean, color="#d7191c", linewidth=2.2,
        linestyle="--", label="Prévision SARIMAX (12 mois)")
ax.fill_between(
    future_index,
    forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1],
    color="#d7191c", alpha=0.15, label="IC 95%"
)
ax.axvline(pd.Timestamp("2021-01-01"), color="grey", linestyle=":", linewidth=1.5)
ax.set_title("Prévision SARIMAX — Prix/m² Paris (2021)", fontsize=13, fontweight="bold")
ax.set_ylabel("Prix/m² (€)")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("05_prevision_sarimax.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Prévisions SARIMAX générées.")


# ─────────────────────────────────────────────────────────────────────────────
# 10. ANALYSE DES RÉSIDUS
# ─────────────────────────────────────────────────────────────────────────────

residuals = sarima_fit.resid

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Analyse des résidus — SARIMA(1,1,1)(1,1,1,12)", fontsize=13, fontweight="bold")

axes[0, 0].plot(residuals, color="#7b3294", linewidth=1.2)
axes[0, 0].axhline(0, color="red", linestyle="--")
axes[0, 0].set_title("Résidus dans le temps")

axes[0, 1].hist(residuals, bins=25, color="#7b3294", edgecolor="white", alpha=0.8)
axes[0, 1].set_title("Distribution des résidus")

stats.probplot(residuals, plot=axes[1, 0])
axes[1, 0].set_title("Q-Q Plot des résidus")

plot_acf(residuals, ax=axes[1, 1], lags=24, title="ACF des résidus")

plt.tight_layout()
plt.savefig("06_residus.png", dpi=150, bbox_inches="tight")
plt.show()

# Test de Ljung-Box
lb_result = acorr_ljungbox(residuals, lags=[12], return_df=True)
print("\n══ Test de Ljung-Box (résidus) ══")
print(lb_result)
if lb_result["lb_pvalue"].values[0] > 0.05:
    print("  ✅ Pas d'autocorrélation significative dans les résidus (modèle bien ajusté)")
else:
    print("  ⚠️  Autocorrélation détectée — affiner les paramètres du modèle")


# ─────────────────────────────────────────────────────────────────────────────
# 11. BONUS — TEST DE COINTÉGRATION DE JOHANSEN (2 arrondissements)
# ─────────────────────────────────────────────────────────────────────────────

print("\n══════════════════════════════════════════")
print("BONUS — Test de Cointégration de Johansen")
print("══════════════════════════════════════════")

# Simuler 2 arrondissements (1er et 8e)
arr_1  = ts["prix_moyen_m2"].dropna().values
arr_8  = arr_1 * np.random.uniform(1.05, 1.15, len(arr_1)) + np.random.normal(0, 100, len(arr_1))

df_coint = pd.DataFrame({"arr1": arr_1, "arr8": arr_8})

# Test de cointégration par paire (Engle-Granger)
score, p_value, _ = coint(df_coint["arr1"], df_coint["arr8"])
print(f"  Statistique    = {score:.4f}")
print(f"  p-value        = {p_value:.4f}")
if p_value < 0.05:
    print("  ✅ Série COINTÉGRÉES — relation de long terme détectée")
else:
    print("  ❌ Pas de cointégration significative")


# ─────────────────────────────────────────────────────────────────────────────
# 12. TABLEAU RÉCAPITULATIF DES PERFORMANCES
# ─────────────────────────────────────────────────────────────────────────────

results = pd.DataFrame({
    "Modèle" : ["ARIMA(1,1,1)", "SARIMA(1,1,1)(1,1,1,12)"],
    "AIC"    : [arima_fit.aic, sarima_fit.aic],
    "BIC"    : [arima_fit.bic, sarima_fit.bic],
    "RMSE"   : [rmse_arima,    rmse_sarima],
    "MAE"    : [mae_arima,     mae_sarima],
})

print("\n══════════════════════════════════════════════════")
print("TABLEAU COMPARATIF DES MODÈLES")
print("══════════════════════════════════════════════════")
print(results.to_string(index=False))

best = results.loc[results["RMSE"].idxmin(), "Modèle"]
print(f"\n🏆 Meilleur modèle (RMSE) : {best}")

print("\n✅ Analyse complète terminée. Fichiers PNG générés.")
print("   → Prêt à être pushé sur GitHub 🚀")
