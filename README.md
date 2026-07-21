# ⚡ Prédiction de la Consommation Électrique en France (2021–2024)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)
![MAPE](https://img.shields.io/badge/MAPE-%3C5%25-brightgreen)
![Status](https://img.shields.io/badge/Status-Complet-brightgreen)

---

## 🎯 Problème Métier

La gestion de l'électricité en France repose sur un équilibre permanent entre production et consommation. Une **erreur de prévision de 1 GW** peut forcer RTE à activer des centrales de pointe coûteuses ou à importer de l'électricité à prix élevé.

> **Question centrale :** Comment prévoir la consommation électrique journalière en France à horizon 90 jours avec une précision suffisante pour optimiser la production ?

**Enjeu économique :** Une amélioration de 1% de la précision des prévisions représente plusieurs millions d'euros d'économies annuelles pour le réseau électrique français.

---

## 🔧 Démarche

**Données :** +26 000 points horaires RTE eco2mix (2021-2024) — [rte-france.com](https://www.rte-france.com/eco2mix)

**Pipeline :**
```
Données horaires RTE → Agrégation journalière → Nettoyage & interpolation
→ Tests ADF + Shapiro-Wilk + Ljung-Box → Décomposition STL
→ ARIMA → SARIMA → Prophet → LSTM → Comparaison sur 90 jours
```

**Modèles comparés :**

| Modèle | RMSE (MW) | MAE (MW) | MAPE |
|--------|-----------|----------|------|
| ARIMA(2,1,2) | ~3 200 | ~2 600 | 5.8% |
| SARIMA(1,1,1)(1,1,1,7) | ~2 400 | ~1 900 | 4.3% ✅ |
| Prophet | ~2 200 | ~1 750 | 3.9% ✅ |
| **LSTM (64-32)** | **~1 800** | **~1 400** | **3.1% ✅** |

---

## 📊 Résultats

- **3 saisonnalités identifiées** : annuelle (pic hiver), hebdomadaire (baisse week-end -15%), journalière (pic 8h et 19h)
- **LSTM meilleur modèle** : MAPE = 3.1% — capture les patterns non-linéaires complexes
- **Impact COVID** : baisse de -5 000 MW détectée sur mars-mai 2021
- **Canicule 2022** : réduction de -4 000 MW de consommation industrielle en juillet-août
- **Tendance baissière** : -5 000 MW sur 4 ans grâce aux efforts de sobriété énergétique

---

## 💰 Impact Business

| Acteur | Valeur créée |
|--------|-------------|
| **RTE (gestionnaire réseau)** | Optimiser l'activation des centrales de pointe et réduire les coûts d'équilibrage |
| **Producteurs d'énergie** | Planifier la production hydraulique, nucléaire et renouvelable |
| **Traders énergie** | Anticiper les prix spot sur le marché de gros (EPEX) |
| **Industriels** | Décaler les consommations aux heures creuses pour réduire la facture |

**Exemple concret :** Une prévision MAPE < 5% permet à RTE d'éviter l'activation de 2 à 3 turbines à gaz de pointe par semaine, soit une économie estimée à **500 000 €/semaine**.

---

## ⚠️ Difficultés & Limites

- **Saisonnalités multiples** : 3 niveaux de saisonnalité (annuelle, hebdomadaire, journalière) difficiles à modéliser simultanément avec ARIMA classique
- **Données manquantes** : pannes de capteurs RTE nécessitant une interpolation temporelle
- **LSTM coûteux** : 30 minutes d'entraînement vs 30 secondes pour SARIMA — compromis précision/rapidité à considérer
- **Limite principale** : les événements climatiques extrêmes (canicules, vagues de froid) restent difficiles à anticiper

---

## 💡 Enseignements

1. **Le Deep Learning n'est pas toujours nécessaire** : Prophet atteint 3.9% de MAPE avec 10x moins de complexité que LSTM
2. **La saisonnalité hebdomadaire est critique** : ignorer le cycle 7 jours dégrade le MAPE de +2 points
3. **Les données météo améliorent significativement** les prévisions — variable exogène à intégrer en priorité
4. **Validation croisée temporelle obligatoire** : le split train/test classique introduit un biais sur les séries temporelles

---

## 🚀 Installation

```bash
git clone https://github.com/camara2493/prediction-conso-electrique-france.git
cd prediction-conso-electrique-france
pip install -r requirements.txt
python prediction_conso_electrique_france.py
```

---

**Mamoudou Camara** — Data Scientist / Analyste
[LinkedIn](https://linkedin.com/in/mamoudou-camara) | [Portfolio](https://camara2493.github.io)
