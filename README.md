# 🏙️ Analyse de Série Temporelle — Marché Immobilier Parisien (2010–2020)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![StatsModels](https://img.shields.io/badge/StatsModels-0.14-orange)
![Status](https://img.shields.io/badge/Status-Complet-brightgreen)

## 📌 Présentation

Ce projet analyse l'évolution des **prix au m² des appartements parisiens** de 2010 à 2020 à partir des données de la **Base des Demandes de Valeurs Foncières (DVF)** disponibles sur [data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/).

Il couvre l'ensemble du pipeline data science appliqué aux séries temporelles : du nettoyage des données brutes jusqu'aux **prévisions SARIMAX pour 2021**, en passant par les tests statistiques, la modélisation ARIMA/SARIMA et l'analyse des résidus.

---

## 🎯 Objectifs

- Construire une série temporelle mensuelle du prix moyen au m² à Paris
- Détecter tendances et saisonnalités dans le marché immobilier
- Modéliser et prévoir les prix futurs via ARIMA, SARIMA et SARIMAX
- Intégrer des variables exogènes (taux d'intérêt, inflation)
- Analyser les relations de long terme entre arrondissements (cointégration)

---

## 📂 Structure du Projet

```
paris-immobilier-series-temporelles/
│
├── paris_immobilier_series_temporelles.py  # Script principal complet
├── notebooks/
│   └── analyse_complete.ipynb              # Version Jupyter Notebook
├── data/
│   └── README_data.md                      # Instructions téléchargement DVF
├── outputs/
│   ├── 01_visualisation_serie.png
│   ├── 02_normalite.png
│   ├── 03_decomposition.png
│   ├── 04_acf_pacf.png
│   ├── 05_prevision_sarimax.png
│   └── 06_residus.png
├── requirements.txt
└── README.md
```

---

## 🔬 Méthodologie

### 1. Chargement & Filtrage
- Transactions parisiennes uniquement (`code_postal` 75XXX)
- Filtrage sur `type_local = "Appartement"`
- Calcul du prix/m² : `valeur_fonciere / surface_reelle_bati`
- Agrégation mensuelle → série temporelle

### 2. Nettoyage
- Suppression des valeurs manquantes
- Élimination des valeurs aberrantes (méthode IQR × 3)
- Filtrage des surfaces < 9 m²

### 3. Analyses Statistiques
| Test | Objectif |
|------|----------|
| **Shapiro-Wilk** | Vérification de la normalité |
| **Dickey-Fuller augmenté (ADF)** | Test de stationnarité |
| **Ljung-Box** | Autocorrélation des résidus |
| **Cointégration (Engle-Granger)** | Relations long terme inter-arrondissements |

### 4. Modélisation
| Modèle | Paramètres | Usage |
|--------|-----------|-------|
| **ARIMA** | (1,1,1) | Baseline |
| **SARIMA** | (1,1,1)(1,1,1,12) | Saisonnalité annuelle |
| **SARIMAX** | (1,1,1)(1,1,1,12) + exog | Variable exogène (taux BCE) |

### 5. Évaluation
- Métriques : **RMSE**, **MAE**, **AIC**, **BIC**
- Analyse des résidus (Q-Q plot, ACF, distribution)
- Split Train (80%) / Test (20%)

---

## 📈 Résultats Clés

- **Tendance haussière** continue : ~6 000 €/m² en 2010 → ~11 000 €/m² en 2020
- **Saisonnalité** détectée : pic des prix en été (juin–août), creux en hiver
- **Impact COVID-19** visible : baisse significative au T2 2020
- **SARIMA** surpasse ARIMA grâce à la capture de la saisonnalité annuelle
- **Cointégration** détectée entre arrondissements centraux (1er, 4e, 8e)

---

## 🚀 Installation & Utilisation

```bash
# Cloner le dépôt
git clone https://github.com/[ton-username]/paris-immobilier-series-temporelles.git
cd paris-immobilier-series-temporelles

# Installer les dépendances
pip install -r requirements.txt

# Lancer l'analyse complète
python paris_immobilier_series_temporelles.py
```

### Données réelles (optionnel)
Télécharger les fichiers DVF sur [data.gouv.fr](http://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/), placer dans `data/` et décommenter les lignes de chargement dans le script.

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
```

---

## 💡 Axes d'Amélioration

- [ ] Auto-sélection des paramètres via `pmdarima.auto_arima`
- [ ] Intégration de données macroéconomiques réelles (inflation INSEE, taux OAT)
- [ ] Analyse par arrondissement avec test de Johansen multivarié
- [ ] Modèle Prophet de Facebook pour comparaison
- [ ] Dashboard interactif avec Streamlit

---

## 📚 Sources

- [Base DVF — data.gouv.fr](https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/)
- [Dataset simplifié — Kaggle](https://www.kaggle.com/datasets/mssmartypants/paris-housing-price-prediction)
- Box, G.E.P., Jenkins, G.M. (1976). *Time Series Analysis: Forecasting and Control*
- Johansen, S. (1991). *Estimation and Hypothesis Testing of Cointegration Vectors*

---

## 👤 Auteur

**[Ton Nom]** — [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)

*Projet réalisé dans le cadre d'une formation en Data Science / Statistiques Appliquées*
