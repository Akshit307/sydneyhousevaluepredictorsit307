# Sydney house price predictor

Predicts sale prices in three very different Sydney suburbs, trained on 97 sold listings I collected by hand. A Streamlit app turns the model into a simple price estimator.

Built for the SIT307 Machine Learning Distinction task at Deakin University.

![The app estimating a Cronulla house](ss_cronulla_house.png)

## Why these suburbs

Rather than a simple cheap-to-expensive spread, each suburb is a different kind of market:

| Suburb | Market | Listings |
|---|---|---|
| Newtown | Inner-west, mostly units, close to the CBD | 33 |
| Castle Hill | Hills District, family houses and new units near the metro line | 31 |
| Cronulla | Beachside, houses and semis with a lifestyle premium | 33 |

The data covers sales from November 2025 to September 2026, priced from $402,500 to $6.3 million.

## Results

Three models were compared with 5-fold cross-validation and a held-out test set:

| Model | Test RMSE | Test R² |
|---|---|---|
| Linear Regression | $552,647 | 0.811 |
| Random Forest | $419,195 | 0.891 |
| Gradient Boosting | $438,291 | 0.881 |

Random Forest did best on the test set. The app currently loads the Gradient Boosting model, which is a close second.

The biggest errors were mostly Cronulla houses. Distance to the beach is one value per suburb, so the model can't see that a waterfront house is worth far more than one a few streets back.

## Limitations

- **Small dataset.** 97 listings is enough to show the method, not to price a real home. The cross-validation scores vary a lot between folds, which is a sign of that.
- **Missing land sizes.** About half the listings (mostly units) have no land size.
- **Suburb-level distances.** Distances to the CBD, train and beach are the same for every property in a suburb.
- **Rare property types.** Townhouses, villas and duplexes appear only once each.

## Running it

```bash
pip install pandas scikit-learn joblib streamlit
streamlit run app.py
```

The notebook `sydney_housing_ml.ipynb` covers the full pipeline: exploration, feature engineering, model comparison, error analysis and exporting `model.pkl`.

## Files

| File | What it is |
|---|---|
| `property_data.csv` | The 97 hand-collected listings |
| `sydney_housing_ml.ipynb` | Full analysis and model training |
| `app.py` | Streamlit price estimator |
| `model.pkl` | Trained model the app loads |
| `fig_*.png`, `ss_*.png` | Charts and app screenshots |
