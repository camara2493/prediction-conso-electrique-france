# =============================================================================
# PROJET : Prédiction de la Consommation Électrique en France
# Auteur  : Mamoudou Camara
# Source  : RTE - Réseau de Transport d'Électricité (eco2mix)
# Période : 2021-2024 (données horaires)
# Modèles : ARIMA, SARIMA, Prophet, LSTM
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
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# Machine Learning
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    print("⚠️  Prophet non installé — pip install prophet")
    PROPHET_AVAILABLE = False

# TensorFlow / LSTM
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    KERAS_AVAILABLE = True
    print(f"✅ TensorFlow {tf.__version__} détecté")
except ImportError:
    print("⚠️  TensorFlow non installé — pip install tensorflow")
    KERAS_AVAILABLE = False

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("muted")
pd.set_option("display.float_format", "{:.2f}".format)
print("✅ Imports chargés avec succès.")


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT & SIMULATION DES DONNÉES RTE
# ─────────────────────────────────────────────────────────────────────────────

def generate_rte_data(start: str = "2021-01-01",
                      end:   str = "2024-12-31",
                      freq:  str = "h",
                      seed:  int = 42) -> pd.DataFrame:
    """
    Génère des données horaires synthétiques réalistes simulant l'eco2mix RTE.
    Pour utiliser les vraies données :
      → https://www.rte-france.com/eco2mix/telecharger-les-indicateurs
      → pd.read_csv("eco2mix-national-cons-def.csv", sep=";", parse_dates=["Date - Heure"])
    """
    rng   = np.random.default_rng(seed)
    index = pd.date_range(start, end, freq=freq)
    n     = len(index)

    # Tendance légèrement décroissante (sobriété énergétique)
    trend = np.linspace(55_000, 50_000, n)

    # Saisonnalité annuelle (pic hiver, creux été)
    seasonal_annual = 15_000 * np.cos(2 * np.pi * (index.dayofyear - 15) / 365)

    # Saisonnalité hebdomadaire (moins le week-end)
    seasonal_weekly = -3_000 * (index.dayofweek >= 5).astype(float)

    # Saisonnalité journalière (pic matin 8h et soir 19h)
    seasonal_daily  = (
        4_000 * np.sin(2 * np.pi * (index.hour - 6) / 24) +
        2_000 * np.sin(4 * np.pi * (index.hour - 6) / 24)
    )

    # Choc COVID (mars-mai 2021)
    covid = np.where(
        (index >= "2021-03-01") & (index <= "2021-05-31"), -5_000, 0
    )

    # Canicule 2022 (effet refroidissement, baisse industrie)
    canicule = np.where(
        (index >= "2022-07-15") & (index <= "2022-08-15"), -4_000, 0
    )

    # Bruit gaussien
    noise = rng.normal(0, 1_500, n)

    consommation = trend + seasonal_annual + seasonal_weekly + seasonal_daily + covid + canicule + noise
    consommation = np.clip(consommation, 20_000, 100_000)

    df = pd.DataFrame({
        "datetime"     : index,
        "consommation" : np.round(consommation, 0),   # MW
        "temperature"  : np.round(10 + 12 * np.sin(2 * np.pi * (index.dayofyear - 80) / 365)
                                   + rng.normal(0, 2, n), 1),
    })
    return df


# ── Chargement ────────────────────────────────────────────────────────────────
df_raw = generate_rte_data()
print(f"📦 Données chargées : {len(df_raw):,} points horaires")
print(df_raw.head())


# ─────────────────────────────────────────────────────────────────────────────
# 2. NETTOYAGE & AGRÉGATION JOURNALIÈRE
# ─────────────────────────────────────────────────────────────────────────────

df = df_raw.copy()
df["datetime"] = pd.to_datetime(df["datetime"])
df.set_index("datetime", inplace=True)

# Valeurs manquantes
print(f"\nValeurs manquantes : {df.isnull().sum().sum()}")
df.interpolate(method="time", inplace=True)

# Agrégation journalière
df_daily = df.resample("D").agg({
    "consommation": "mean",
    "temperature" : "mean"
}).round(1)

print(f"✅ Série journalière : {len(df_daily)} jours ({df_daily.index[0].date()} → {df_daily.index[-1].date()})")
print(df_daily.head(10))


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUALISATION EXPLORATOIRE
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 1, figsize=(15, 12))
fig.suptitle("Consommation électrique en France — Analyse exploratoire (2021–2024)",
             fontsize=14, fontweight="bold")

# Série complète
axes[0].plot(df_daily.index, df_daily["consommation"], color="#2c7bb6",
             linewidth=0.8, alpha=0.7, label="Consommation journalière")
rolling_30 = df_daily["consommation"].rolling(30, center=True).mean()
axes[0].plot(df_daily.index, rolling_30, color="#d7191c", linewidth=2,
             label="Moyenne mobile 30 jours")
axes[0].axvspan(pd.Timestamp("2021-03-01"), pd.Timestamp("2021-05-31"),
                alpha=0.15, color="orange", label="Restrictions COVID")
axes[0].axvspan(pd.Timestamp("2022-07-15"), pd.Timestamp("2022-08-15"),
                alpha=0.15, color="red", label="Canicule 2022")
axes[0].set_ylabel("Consommation (MW)")
axes[0].legend(fontsize=9)
axes[0].set_title("Évolution de la consommation électrique")

# Profil moyen par mois
monthly_avg = df_daily.groupby(df_daily.index.month)["consommation"].mean()
mois_labels = ["Jan", "Fév", "Mar", "Avr", "Mai", "Jun",
                "Jul", "Aoû", "Sep", "Oct", "Nov", "Déc"]
bars = axes[1].bar(mois_labels, monthly_avg.values, color=sns.color_palette("coolwarm", 12))
axes[1].set_title("Consommation moyenne par mois (saisonnalité annuelle)")
axes[1].set_ylabel("Consommation moyenne (MW)")
for bar, val in zip(bars, monthly_avg.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=8)

# Profil journalier moyen
hourly_avg = df_raw.groupby(df_raw["datetime"].dt.hour)["consommation"].mean()
axes[2].plot(hourly_avg.index, hourly_avg.values, color="#1a9641",
             linewidth=2.5, marker="o", markersize=4)
axes[2].fill_between(hourly_avg.index, hourly_avg.values, alpha=0.2, color="#1a9641")
axes[2].set_title("Profil journalier moyen (saisonnalité horaire)")
axes[2].set_xlabel("Heure")
axes[2].set_ylabel("Consommation moyenne (MW)")
axes[2].set_xticks(range(0, 24, 2))

plt.tight_layout()
plt.savefig("01_exploration_conso.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Figure 1 sauvegardée.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TESTS STATISTIQUES
# ─────────────────────────────────────────────────────────────────────────────

serie = df_daily["consommation"].dropna()

# ── Shapiro-Wilk ──────────────────────────────────────────────────────────────
sample_sw = serie.sample(50, random_state=42)
stat_sw, p_sw = shapiro(sample_sw)
print("\n══ TEST SHAPIRO-WILK (Normalité) ══")
print(f"  W = {stat_sw:.4f} | p-value = {p_sw:.4f}")
print(f"  → {'Distribution NORMALE' if p_sw > 0.05 else 'Distribution NON NORMALE'}")

# ── ADF ───────────────────────────────────────────────────────────────────────
def adf_test(series, label=""):
    result = adfuller(series.dropna(), autolag="AIC")
    stationnaire = result[1] < 0.05
    print(f"\n══ ADF Test : {label} ══")
    print(f"  ADF Stat = {result[0]:.4f} | p-value = {result[1]:.4f}")
    print(f"  → {'✅ STATIONNAIRE' if stationnaire else '❌ NON STATIONNAIRE'}")
    return stationnaire

stat0 = adf_test(serie, "Série originale")
serie_diff = serie.diff().dropna()
stat1 = adf_test(serie_diff, "1ère différence")

# ── Q-Q Plot & histogramme ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(serie, bins=40, color="#2c7bb6", edgecolor="white", alpha=0.8)
axes[0].set_title("Distribution de la consommation journalière")
axes[0].set_xlabel("MW")
stats.probplot(serie, plot=axes[1])
axes[1].set_title("Q-Q Plot (Normalité)")
plt.tight_layout()
plt.savefig("02_tests_normalite.png", dpi=150, bbox_inches="tight")
plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 5. DÉCOMPOSITION & ACF/PACF
# ─────────────────────────────────────────────────────────────────────────────

decomp = seasonal_decompose(serie, model="additive", period=365)

fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
fig.suptitle("Décomposition STL — Consommation électrique France", fontsize=13, fontweight="bold")
for ax, (data, label, color) in zip(axes, [
    (decomp.observed,  "Observée",    "#2c7bb6"),
    (decomp.trend,     "Tendance",    "#d7191c"),
    (decomp.seasonal,  "Saisonnalité","#1a9641"),
    (decomp.resid,     "Résidus",     "#7b3294"),
]):
    ax.plot(data, color=color, linewidth=1.2)
    ax.set_ylabel(label, fontsize=10)
plt.tight_layout()
plt.savefig("03_decomposition.png", dpi=150, bbox_inches="tight")
plt.show()

# ACF / PACF
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf (serie_diff, ax=axes[0], lags=60, title="ACF — 1ère différence")
plot_pacf(serie_diff, ax=axes[1], lags=60, title="PACF — 1ère différence", method="ywm")
plt.tight_layout()
plt.savefig("04_acf_pacf.png", dpi=150, bbox_inches="tight")
plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 6. SPLIT TRAIN / TEST
# ─────────────────────────────────────────────────────────────────────────────

HORIZON = 90  # prévision 90 jours
train = serie.iloc[:-HORIZON]
test  = serie.iloc[-HORIZON:]
print(f"\n📊 Train : {len(train)} jours | Test : {len(test)} jours")

results = {}

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    results[name] = {"RMSE": rmse, "MAE": mae, "MAPE (%)": mape}
    print(f"  {name:30s} → RMSE: {rmse:,.0f} MW | MAE: {mae:,.0f} MW | MAPE: {mape:.2f}%")
    return y_pred


# ─────────────────────────────────────────────────────────────────────────────
# 7. MODÈLE ARIMA
# ─────────────────────────────────────────────────────────────────────────────

print("\n⚙️  Ajustement ARIMA(2,1,2)...")
arima_fit  = ARIMA(train, order=(2, 1, 2)).fit()
arima_pred = arima_fit.forecast(steps=HORIZON)
arima_pred = pd.Series(arima_pred.values, index=test.index)
evaluate("ARIMA(2,1,2)", test, arima_pred)


# ─────────────────────────────────────────────────────────────────────────────
# 8. MODÈLE SARIMA
# ─────────────────────────────────────────────────────────────────────────────

print("\n⚙️  Ajustement SARIMA(1,1,1)(1,1,1,7)...")
sarima_fit  = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,7)).fit(disp=False)
sarima_pred = sarima_fit.forecast(steps=HORIZON)
sarima_pred = pd.Series(sarima_pred.values, index=test.index)
evaluate("SARIMA(1,1,1)(1,1,1,7)", test, sarima_pred)


# ─────────────────────────────────────────────────────────────────────────────
# 9. MODÈLE PROPHET
# ─────────────────────────────────────────────────────────────────────────────

if PROPHET_AVAILABLE:
    print("\n⚙️  Ajustement Prophet...")
    df_prophet = train.reset_index().rename(columns={"datetime": "ds", "consommation": "y"})

    model_prophet = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
    )
    model_prophet.fit(df_prophet)

    future         = model_prophet.make_future_dataframe(periods=HORIZON)
    forecast_p     = model_prophet.predict(future)
    prophet_pred   = forecast_p.set_index("ds")["yhat"].iloc[-HORIZON:]
    prophet_pred.index = test.index
    evaluate("Prophet", test, prophet_pred)
else:
    prophet_pred = None
    print("⚠️  Prophet ignoré (non installé)")


# ─────────────────────────────────────────────────────────────────────────────
# 10. MODÈLE LSTM
# ─────────────────────────────────────────────────────────────────────────────

if KERAS_AVAILABLE:
    print("\n⚙️  Ajustement LSTM...")

    LOOK_BACK = 30  # fenêtre glissante 30 jours

    scaler     = MinMaxScaler()
    train_sc   = scaler.fit_transform(train.values.reshape(-1, 1))
    full_sc    = scaler.transform(serie.values.reshape(-1, 1))

    def create_sequences(data, look_back):
        X, y = [], []
        for i in range(look_back, len(data)):
            X.append(data[i - look_back:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)

    X_train, y_train = create_sequences(train_sc, LOOK_BACK)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

    # Architecture LSTM
    model_lstm = Sequential([
        LSTM(64, return_sequences=True, input_shape=(LOOK_BACK, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model_lstm.compile(optimizer="adam", loss="mse")
    model_lstm.summary()

    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = model_lstm.fit(
        X_train, y_train,
        epochs=30, batch_size=32,
        validation_split=0.1,
        callbacks=[es],
        verbose=1
    )

    # Prédiction LSTM (fenêtre glissante)
    last_window = full_sc[len(train) - LOOK_BACK: len(train)]
    lstm_preds_sc = []
    current = last_window.copy()

    for _ in range(HORIZON):
        x_input = current[-LOOK_BACK:].reshape(1, LOOK_BACK, 1)
        pred    = model_lstm.predict(x_input, verbose=0)[0, 0]
        lstm_preds_sc.append(pred)
        current = np.append(current, [[pred]], axis=0)

    lstm_pred = scaler.inverse_transform(np.array(lstm_preds_sc).reshape(-1, 1)).flatten()
    lstm_pred = pd.Series(lstm_pred, index=test.index)
    evaluate("LSTM (64-32)", test, lstm_pred)

    # Courbe de perte
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.history["loss"],     label="Train Loss", color="#2c7bb6")
    ax.plot(history.history["val_loss"], label="Val Loss",   color="#d7191c")
    ax.set_title("Courbe d'apprentissage LSTM")
    ax.set_xlabel("Époque")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig("05_lstm_loss.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    lstm_pred = None
    print("⚠️  LSTM ignoré (TensorFlow non installé)")


# ─────────────────────────────────────────────────────────────────────────────
# 11. COMPARAISON VISUELLE DES MODÈLES
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(15, 6))
ax.plot(train.index[-120:], train.iloc[-120:], color="#2c7bb6",
        linewidth=1.5, label="Données d'entraînement")
ax.plot(test.index, test, color="black", linewidth=2, label="Données réelles (test)")
ax.plot(test.index, arima_pred,  color="#e66101", linewidth=1.5, linestyle="--", label="ARIMA")
ax.plot(test.index, sarima_pred, color="#1a9641", linewidth=1.5, linestyle="--", label="SARIMA")

if prophet_pred is not None:
    ax.plot(test.index, prophet_pred, color="#7b3294", linewidth=1.5, linestyle="--", label="Prophet")
if lstm_pred is not None:
    ax.plot(test.index, lstm_pred, color="#d7191c", linewidth=2, linestyle="-.", label="LSTM")

ax.set_title("Comparaison des modèles — Prévision 90 jours", fontsize=13, fontweight="bold")
ax.set_ylabel("Consommation (MW)")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("06_comparaison_modeles.png", dpi=150, bbox_inches="tight")
plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 12. ANALYSE DES RÉSIDUS (meilleur modèle)
# ─────────────────────────────────────────────────────────────────────────────

residuals = sarima_fit.resid

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("Analyse des résidus — SARIMA(1,1,1)(1,1,1,7)", fontsize=13, fontweight="bold")
axes[0,0].plot(residuals, color="#7b3294", linewidth=1)
axes[0,0].axhline(0, color="red", linestyle="--")
axes[0,0].set_title("Résidus dans le temps")
axes[0,1].hist(residuals, bins=30, color="#7b3294", edgecolor="white", alpha=0.8)
axes[0,1].set_title("Distribution des résidus")
stats.probplot(residuals, plot=axes[1,0])
axes[1,0].set_title("Q-Q Plot")
plot_acf(residuals, ax=axes[1,1], lags=30, title="ACF des résidus")
plt.tight_layout()
plt.savefig("07_residus.png", dpi=150, bbox_inches="tight")
plt.show()

lb = acorr_ljungbox(residuals, lags=[14], return_df=True)
print(f"\n══ Ljung-Box : p-value = {lb['lb_pvalue'].values[0]:.4f}")
print(f"  → {'✅ Résidus non corrélés (modèle bien ajusté)' if lb['lb_pvalue'].values[0] > 0.05 else '⚠️  Autocorrélation dans les résidus'}")


# ─────────────────────────────────────────────────────────────────────────────
# 13. TABLEAU RÉCAPITULATIF
# ─────────────────────────────────────────────────────────────────────────────

df_results = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Modèle"})
df_results = df_results.sort_values("MAPE (%)").reset_index(drop=True)

print("\n══════════════════════════════════════════════════════════")
print("TABLEAU COMPARATIF DES MODÈLES")
print("══════════════════════════════════════════════════════════")
print(df_results.to_string(index=False))

best = df_results.iloc[0]["Modèle"]
mape_best = df_results.iloc[0]["MAPE (%)"]
print(f"\n🏆 Meilleur modèle : {best} (MAPE = {mape_best:.2f}%)")
if mape_best < 5:
    print("   ✅ Objectif MAPE < 5% atteint !")

print("\n✅ Analyse complète terminée. 7 fichiers PNG générés.")
print("   → Prêt à être pushé sur GitHub 🚀")
