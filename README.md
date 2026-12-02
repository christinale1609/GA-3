# Estimating Scope 3 Emissions with kNN and Regression Trees

RSM8413 Machine Learning Analytics, Group Assignment 3 (Team 15).

The goal is to estimate a company's Scope 3 (value-chain) emissions, expressed as a monetised cost in USD, from its industry, country, revenue and Scope 1/2 emissions. The data come from the Impact-Weighted Accounts project at Harvard Business School (Serafeim and Velez Caicedo, 2022). Training data: 7,179 firm-years of 1,548 companies. Test data: 1,829 firm-years of 388 other companies.

## Approach

- **Target:** log10(Scope 3). Raw values are extremely skewed, and the score is the error in log10, so being off by 2× costs the same for small and large firms.
- **Validation by company:** a company explains about 95% of the variation in log10(Scope 3), so all years of a company stay in the same fold (`GroupKFold`, `GroupShuffleSplit`). Splitting years across folds makes kNN look about twice as accurate as it is (MAE 0.18 vs 0.33).
- **Industry and country:** each is replaced by its typical log10(Scope 3 / Revenue), learned from the training folds only and shrunk towards the overall median for small groups. This beats 106 dummy variables for kNN.
- **kNN:** standardised log10 revenue, Scope 1, Scope 2, and the industry/country encodings, with tuned weights in the distance (Scope 2 at 0.25, country at 0.1) and k = 80, distance-weighted.
- **Tree (CART):** at least 50 records per leaf for interpretation; the tuned tree uses 75.
- **Final model:** 80% kNN + 20% tree, averaged on the log scale and refit on all training data.

## Results (mean absolute error of log10 Scope 3)

| Model | Repeated grouped CV (10 splits) | Validation companies |
|---|---|---|
| Rule of thumb: revenue × industry median intensity | 0.379 | 0.370 |
| Best regression tree | 0.352 | 0.349 |
| Best kNN | 0.326 | 0.316 |
| **80% kNN + 20% tree (final)** | **0.324** | **0.316** |

An error of 0.32 means a typical estimate is off by a factor of about 2.1.

## Files

| File | Contents |
|---|---|
| `Team15_Scope3.ipynb` | All code: exploration, kNN, tree, comparison, final model |
| `Team15predictions.txt` | 1,829 Scope 3 predictions in USD, in `RowID` order |
| `figures/` | Charts saved by the notebook |

## How to run

1. Put `Scope3Training.csv` and `Scope3Test.csv` in the same folder as the notebook. The data are not included in this repository.
2. `pip install -r requirements.txt`
3. Kernel → Restart & Run All (about 1 minute). The notebook rewrites `Team15predictions.txt` and `figures/`.

Results are deterministic (`random_state = 42`). Different library versions can change the last decimals of the cross-validation scores.
