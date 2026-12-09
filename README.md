# Autonomous Supply Chain Optimization

**Probabilistic demand forecasting · scenario-based inventory planning · decision support**

This extension adds a reproducible UCI Online Retail experiment and a capacity-constrained replenishment controller while preserving the original Favorita research below.

- Three hypothetical fulfillment markets and six SKUs selected on training data.
- Direct seven-day forecasts: seasonal naive, moving average and global Poisson gradient boosting.
- Chronological model selection, independent calibration of joint residual scenarios and a held-out evaluation.
- Multi-period scenario LP with shared supplier capacity and scenario-dependent inventory/lost-sales outcomes; rolling implementation executes only the first order.
- Eighteen planned backtests across three policies, two supplier capacity regimes and three lost-sale penalties.
- Lightweight interactive Streamlit dashboard, with Python 3.12 and 3.14 dependency constraints.

## Live demonstration and measured results

[Open the Streamlit demonstration](https://joseph-supplychain-ai.streamlit.app/). The dashboard uses published evaluation metrics and an illustrative interactive replenishment planner, without training at startup.

[CI run 48336529207](https://github.com/Joseph9464/retail-demand-forecasting/actions/runs/48336529207) completed successfully, including nine targeted tests, public UCI dataset acquisition, eighteen inventory backtests and dashboard smoke tests. The archive contained 541,909 source transactions; the daily panel contains 6,714 observations across 18 market/SKU series.

The chronological validation selected the moving average, not the Poisson gradient boosting model. On the 63 seven-day holdout origins, moving-average MAE was 41.65 versus 50.02 for seasonal naive. The Poisson gradient boosting predictions were numerically extreme (test MAE approximately 116 million); this model is unsuitable for decision-making and was not used by the inventory controllers. The empirical P10–P90 interval coverage was only 68.14% (nominal 80%). A revised model must address outliers and numerical instability using development data; subsequent comparisons on this observed holdout are exploratory.

At lost-sale penalty 3, the rolling backtests yielded:

| Supplier regime | Policy | Hypothetical cost | Fill rate |
| --- | --- | ---: | ---: |
| Normal | Moving average | 81,742.53 | 61.82% |
| Normal | Deterministic LP | 88,874.92 | 55.06% |
| Normal | Stochastic LP | 81,521.00 | 63.56% |
| Disruption | Moving average | 82,797.99 | 60.70% |
| Disruption | Deterministic LP | 88,653.04 | 56.76% |
| Disruption | Stochastic LP | 81,888.90 | 63.42% |

The stochastic policy reduced cost by approximately 0.27% under normal supply and 1.10% under disruption relative to the moving-average stock policy, with fill-rate gains of 1.75 and 2.73 percentage points, respectively. These are descriptive results for one historical purchase sequence, not real-world impact or a guarantee. A shared capacity of 665.5 modeled units/day, extreme purchase spikes and simplified stock rules limit service levels.

[Forecast metrics](demo_supplychain/forecast_metrics.json) · [Inventory metrics](demo_supplychain/inventory_metrics.json) · [Data provenance](demo_supplychain/provenance.json) · [Complete run artifacts](https://github.com/Joseph9464/retail-demand-forecasting/actions/runs/48336529207/artifacts/16299874080) (30-day retention).

### Reproduce the extension

```bash
python -m pip install -r streamlit_supplychain/requirements.txt scikit-learn==1.6.1 openpyxl==3.1.5 pytest==8.3.5
python -m pytest -q tests/test_supplychain.py
python -m supplychain.data --output artifacts/uci
python -m supplychain.forecast --panel artifacts/uci/panel.csv --output artifacts/supplychain
python -m supplychain.inventory --forecasts artifacts/supplychain/forecast_arrays.npz --output artifacts/supplychain
mkdir -p demo_supplychain
cp artifacts/supplychain/{forecast_metrics.json,inventory_metrics.json,daily_forecasts.csv} demo_supplychain/
streamlit run streamlit_supplychain/app.py
```

For reproducible training, use Python 3.12. The public dashboard does not train models at startup. See [evaluation protocol](docs/supplychain_protocol.md) and [CI workflow](.github/workflows/supplychain-evaluation.yml).

The new benchmark completed successfully in the linked CI run; the hosted app's latest synchronized version still needs a browser check. UCI transactions are recorded purchases, not unconstrained demand; warehouses, costs and disruptions are hypothetical. Forecast intervals are empirical, not a coverage guarantee. The original Favorita results are separate legacy artifacts and have not been independently rerun. No claim of production autonomy or business savings is made.

---

# Prévision de demande retail — Store Sales (Corporación Favorita)

Projet portfolio ACSYON : construire un système de prévision des ventes plus fiable
que la baseline actuelle (moyenne mobile 4 semaines) et chiffrer le gain économique.

**Statut : projet complet (Phases 0 à 5).**

## Adaptation du brief (M5 -> Store Sales)

Le brief original de ce projet est calqué sur la compétition M5 (Walmart). Il a été
adapté ici au dataset **Store Sales - Time Series Forecasting** (Favorita, Équateur),
plus léger pour démarrer :

| Aspect | Brief générique (M5) | Adapté à Store Sales |
|---|---|---|
| Horizon | 28 jours | 16 jours (horizon réel du test Kaggle) |
| Granularité | store x item x jour | store_nbr x family x jour (54 magasins x 33 familles = 1782 séries) |
| Métrique compétition | WRMSSE | RMSLE |
| Features additionnelles | promo, prix, calendrier | + prix du pétrole (Équateur exportateur), jours fériés avec transferts |

## Structure du projet

- `data/` — brut/interim/processed (gitignoré)
- `notebooks/` — EDA, baselines, feature engineering, LightGBM, deep learning, simulation business
- `src/retail_forecast/` — code réutilisable (chargement, features, métriques, baselines, évaluation, simulation de stock)
- `config/config.yaml` — horizon, seed, chemins, dates de split
- `reports/` — figures EDA et tableaux comparatifs (`model_comparison.csv`, `business_simulation.csv`)
- `models/lightgbm_best.txt` — meilleur modèle LightGBM sauvegardé
- `tests/` — tests unitaires sur les métriques et la simulation de stock (pytest)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate       # PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Placer son `kaggle.json` dans `%USERPROFILE%\.kaggle\kaggle.json` (ou le token au nouveau
format dans `%USERPROFILE%\.kaggle\access_token`), puis :

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
```

(Nécessite d'avoir accepté les règles de la compétition sur kaggle.com au préalable.)

## Méthode

1. **Cadrage et EDA** (`notebooks/01_eda.ipynb`) — saisonnalités, intermittence, événements
   exceptionnels (séisme 2016), effet promo/paydays/jours fériés.
2. **Baselines statistiques** (`notebooks/02_baselines.ipynb`) — naïve saisonnière, moyenne
   mobile 4 semaines (méthode actuelle), Holt-Winters. Validation rolling-origin (3 fenêtres
   de test de 16 jours, jamais de CV aléatoire).
3. **Machine learning** (`notebooks/03_feature_engineering_ml.ipynb`,
   `notebooks/04_lightgbm_optuna.ipynb`) — features de lag/calendrier sans fuite
   d'information (décalage >= horizon), LightGBM global, tuning Optuna (30 essais),
   comparaison Tweedie vs MSE.
4. **Deep learning probabiliste** (`notebooks/05_deep_learning_probabiliste.ipynb`) — TFT
   (`darts`) avec sortie quantile P10/P50/P90 sur un sous-ensemble de 60 séries.
5. **Simulation business** (`notebooks/06_business_simulation.ipynb`) — politique de
   commande pilotée par les prévisions vs méthode actuelle, gain économique chiffré et
   analyse de sensibilité.

## Résultats

**RMSLE moyen sur les 3 fenêtres de test rolling-origin (16 jours), par granularité :**

| Granularité | Modèle | RMSLE moyen | Biais moyen |
|---|---|---|---|
| Agrégat total (1 série) | **Holt-Winters** | **0.094** | -19 941 |
| Agrégat total | Naïve saisonnière | 0.103 | -26 788 |
| Agrégat total | Moyenne mobile (actuel) | 0.168 | +1 905 |
| Échantillon 200 séries | **LightGBM Tweedie** | **0.404** | +1.2 |
| Échantillon 200 séries | Holt-Winters | 0.443 | -12.9 |
| Échantillon 200 séries | Moyenne mobile (actuel) | 0.471 | +1.1 |
| Échantillon 200 séries | Naïve saisonnière | 0.545 | -17.9 |
| Population complète (1782 séries) | **LightGBM Tweedie** | **0.402** | -1.9 |
| Population complète | LightGBM MSE | 0.537 | -2.2 |
| Sous-ensemble 60 séries (fenêtre unique) | **TFT (P50)** | **0.467** | +21.9 |
| Sous-ensemble 60 séries (fenêtre unique) | Holt-Winters | 0.484 | +12.6 |

**Enseignements clés :**
- **L'effet promo domine tout le reste** (ventes x7.2 en moyenne avec promo) — feature la
  plus déterminante, bien avant le calendrier ou le prix du pétrole.
- **Le choix de la fonction de perte compte plus que le passage au ML lui-même** :
  LightGBM avec objectif MSE classique (RMSLE 0.537-0.554) est **moins bon que
  Holt-Winters** (0.443) sur ce dataset à forte intermittence (25% des séries ont >50% de
  jours à zéro vente). Avec Tweedie, LightGBM devient le meilleur modèle (0.402-0.404).
- **Le TFT bat de justesse Holt-Winters une fois correctement normalisé** (0.467 vs 0.484)
  et produit des quantiles bien calibrés (84.6% de couverture empirique pour un intervalle
  P10-P90 visant 80%) — mais reste derrière LightGBM Tweedie pour la prévision ponctuelle.
  Une normalisation par série (`darts.dataprocessing.transformers.Scaler`) s'est révélée
  indispensable : sans elle, le RMSLE explosait à 1.21 (biais de -446).

**Gain business (simulation sur la population complète, 1782 séries, fenêtre de 16 jours) :**

| Politique | Coût total | Taux de rupture |
|---|---|---|
| Moyenne mobile 4 semaines (actuel) | 5 365 108 | 38.2% |
| **LightGBM Tweedie + marge de sécurité P90** | **4 102 225** | **9.6%** |

**Gain : -23.5% de coût total**, pour une hypothèse de coût rupture = 3x coût surstock.
Ce gain **dépend fortement du ratio de coût réel** : positif au-delà d'un ratio d'environ
1.8x (jusqu'à +60% pour un ratio de 10x), mais **négatif en dessous** (le modèle sur-ordonne
pour réduire les ruptures, ce qui coûte plus cher si le surstock n'est pas nettement moins
coûteux qu'une rupture). Voir `reports/business_simulation_sensitivity.csv`.

## Limites

1. **Adaptation "P90" en Phase 5 approximée**, pas une vraie prévision probabiliste à
   l'échelle complète : quantile empirique des résidus LightGBM par famille sur une seule
   fenêtre de validation, faute d'un modèle de quantiles ou d'un TFT entraîné sur les 1782
   séries (limité à 60 en Phase 4 pour des raisons de calcul CPU).
2. **Une seule fenêtre de décision testée en Phase 5** (pas de moyenne sur plusieurs
   fenêtres rolling comme en Phases 2-3) — plus sensible au bruit d'une période donnée.
3. **Coûts de rupture/surstock arbitraires et uniformes** par unité, alors qu'ils varient
   probablement par catégorie de produit (périssable vs non) en réalité — à remplacer par
   de vrais coûts RetailChain avant tout déploiement.
4. **Tuning Optuna réduit** à 30 essais (vs 50-100 suggérés) et restreint à ~2 ans
   d'historique pour la fenêtre de validation, par contrainte de calcul CPU local.
5. **Corrélation prix du pétrole/ventes (-0.63) suspectée d'être une corrélation de
   tendance** plutôt que causale (les deux séries évoluent en sens opposé sur toute la
   période 2013-2017) — gardée comme feature mais sans surestimer son pouvoir prédictif.
6. **RMSLE agrégé masque l'hétérogénéité** entre familles (certaines très volumineuses,
   d'autres très intermittentes) — une analyse par famille affinerait les conclusions.
7. **Pas de test A/B réel** — tous les gains chiffrés sont des simulations rétrospectives
   (backtest), pas des mesures d'impact en production.
