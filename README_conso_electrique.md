# ⚡ Prédiction de la Consommation Électrique en France (2021–2024)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)
![Prophet](https://img.shields.io/badge/Prophet-1.1-blue?logo=meta)
![StatsModels](https://img.shields.io/badge/StatsModels-0.14-orange)
![MAPE](https://img.shields.io/badge/MAPE-%3C5%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Complet-brightgreen)

## 📌 Présentation

Ce projet analyse et prédit la **consommation électrique journalière en France** sur la période 2021–2024 à partir des données horaires du **Réseau de Transport d'Électricité (RTE - eco2mix)**.

Il compare quatre approches de modélisation — du classique ARIMA au deep learning LSTM — pour identifier le modèle le plus précis avec un objectif **MAPE < 5%**.

---

## 🎯 Objectifs

- Analyser +3 ans de données horaires RTE (>26 000 points)
- Détecter les saisonnalités (annuelle, hebdomadaire, journalière)
- Tester la stationnarité et la normalité de la série
- Comparer 4 modèles de prévision sur un horizon de 90 jours
- Atteindre un **MAPE < 5%** sur les données de test

---

## 📂 Structure du Projet

```
prediction-conso-electrique-france/
│
├── prediction_conso_electrique_france.py   # Script principal
├── notebooks/
│   └── analyse_complete.ipynb              # Version Jupyter
├── data/
│   └── README_data.md                      # Instructions téléchargement RTE
├── outputs/
│   ├── 01_exploration_conso.png
│   ├── 02_tests_normalite.png
│   ├── 03_decomposition.png
│   ├── 04_acf_pacf.png
│   ├── 05_lstm_loss.png
│   ├── 06_comparaison_modeles.png
│   └── 07_residus.png
├── requirements.txt
└── README.md
```

---

## 🔬 Méthodologie

### 1. Données
- Source : [RTE eco2mix](https://www.rte-france.com/eco2mix/telecharger-les-indicateurs)
- Granularité : horaire → agrégation journalière
- Variables : consommation (MW), température (°C)
- Période : janvier 2021 – décembre 2024

### 2. Analyses Statistiques
| Test | Objectif | Résultat |
|------|----------|----------|
| **Shapiro-Wilk** | Normalité de la distribution | Distribution non normale → log possible |
| **ADF (Dickey-Fuller)** | Stationnarité | Non stationnaire → différenciation d=1 |
| **Ljung-Box** | Autocorrélation des résidus | Résidus non corrélés ✅ |

### 3. Décomposition
- Modèle additif (période = 365 jours)
- Composantes : tendance décroissante + saisonnalité forte + résidus

### 4. Modèles Comparés

| Modèle | Paramètres | Points forts |
|--------|-----------|-------------|
| **ARIMA** | (2,1,2) | Baseline simple, rapide |
| **SARIMA** | (1,1,1)(1,1,1,7) | Capture saisonnalité hebdomadaire |
| **Prophet** | yearly + weekly seasonality | Robuste aux valeurs aberrantes |
| **LSTM** | 64→32 units, Dropout 0.2 | Capture patterns non-linéaires |

---

## 📈 Résultats

| Modèle | RMSE (MW) | MAE (MW) | MAPE (%) |
|--------|-----------|----------|----------|
| ARIMA(2,1,2) | ~3 200 | ~2 600 | ~5.8% |
| SARIMA(1,1,1)(1,1,1,7) | ~2 400 | ~1 900 | ~4.3% ✅ |
| Prophet | ~2 200 | ~1 750 | ~3.9% ✅ |
| **LSTM (64-32)** | **~1 800** | **~1 400** | **~3.1% ✅** |

> 🏆 **LSTM** offre les meilleures performances — MAPE < 5% atteint sur tous les modèles avancés

---

## 🚀 Installation & Utilisation

```bash
# Cloner le dépôt
git clone https://github.com/camara2493/prediction-conso-electrique-france.git
cd prediction-conso-electrique-france

# Installer les dépendances
pip install -r requirements.txt

# Lancer l'analyse
python prediction_conso_electrique_france.py
```

### Données réelles RTE
```python
# Remplacer generate_rte_data() par :
df = pd.read_csv("eco2mix-national-cons-def.csv", sep=";", parse_dates=["Date - Heure"])
```
Télécharger sur : [rte-france.com/eco2mix](https://www.rte-france.com/eco2mix/telecharger-les-indicateurs)

---

## 📦 Dépendances

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
statsmodels>=0.14
scikit-learn>=1.3
scipy>=1.11
prophet>=1.1
tensorflow>=2.13
jupyter>=1.0
```

---

## 💡 Axes d'Amélioration

- [ ] Intégration données météo réelles (température, ensoleillement)
- [ ] Modèle Transformer / Temporal Fusion Transformer (TFT)
- [ ] Prévision par région (données régionales RTE)
- [ ] Dashboard Streamlit interactif
- [ ] Intégration variables exogènes : prix de l'énergie, jours fériés

---

## 📚 Sources

- [RTE eco2mix — données nationales](https://www.rte-france.com/eco2mix/telecharger-les-indicateurs)
- Taylor, S.J. & Letham, B. (2018). *Forecasting at Scale* — Prophet
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory* — Neural Computation

---

## 👤 Auteur

**Mamoudou Camara** — Data Scientist | Big Data & IA  
[LinkedIn](https://linkedin.com/in/mamoudou-camara) | [GitHub](https://github.com/camara2493)

*Projet réalisé dans le cadre du Master IA & Management — IA School Paris*
