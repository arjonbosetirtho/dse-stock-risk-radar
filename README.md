# DSE Stock Risk Radar

Predicting the **next-month volatility** (risk) of stocks listed on the Dhaka Stock Exchange (DSE) with machine-learning regression models.

**Course:** MIS444 – Predictive Analytics in Business  
**Student:** Arjon Bose Tirtho (ID 22204262), Section 01

## Business question
Can we predict how risky a DSE-listed stock will be next month, using its past prices and trading activity, better than the simple rule "next month will be as risky as this month"?

## Approach
1. **Data collection:** daily DSE records (open, high, low, close, volume), 2010 – April 2025.
2. **Preprocessing:** repaired swapped day/month dates in the older data, removed duplicates, invalid prices, market indices and no-trade days, and flagged daily moves above 11%.
3. **Monthly table:** one row per company per month. Companies are ranked each month by traded value, using only information available at that time (no look-ahead).
4. **EDA and feature selection:** distributions, correlations, multicollinearity; features chosen by correlation and Random Forest importance.
5. **Models:** Baseline, Linear/Ridge Regression, Decision Tree, Random Forest, SVM, LightGBM, and a *Balanced Model* (average of four tuned models).
6. **Optimisation:** grid search with time-ordered cross-validation.
7. **Evaluation:** final test period plus walk-forward validation over 63 months, with confidence ranges and a shuffled-target control.
8. **Business output:** a *Risk Radar* that labels each stock Low / Medium / High for the next month.

## Key results
| Check | Balanced Model | Baseline |
|---|---|---|
| Final test (Jul 2024 – Feb 2025), R² | 36.3% | −10.9% |
| Final test, RMSE | 0.963 | 1.270 |
| Walk-forward, 63 months, R² | 43.9% (95% range 38–49%) | 2.4% |

The model's High and Low labels were right in about 70% of past cases. Details, charts and interpretations are in the notebook.

## Repository contents
| File | Description |
|---|---|
| `Arjon_Bose_Tirtho_DSE_Risk_Radar_Project.ipynb` | The full project notebook (all outputs included) |

## How to run
1. Download the dataset (see below) and save it as `DSE_Data.csv` in the same folder as the notebook. On Google Colab, place it at `MyDrive/DataSet/DSE_Data.csv`.
2. Install the libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `lightgbm`.
3. Open the notebook in Jupyter or Colab and choose **Run All**.

## Data
Dhaka Stock Exchange Historical Data (1999–2025) by Sunny, Nafis & Khan (2025), Mendeley Data, DOI: https://doi.org/10.17632/5mww8rb9td.1 (licence CC BY 4.0). The copy used was downloaded from Kaggle: https://www.kaggle.com/datasets/shazidulislam/dhaka-stock-exchange-historical-data-1999-2025. The data file is not included in this repository because of its size.

## Limitations
- The model reacts after volatility rises, so it is late during sudden market-wide shocks.
- The final test period is short (8 months); the walk-forward result is the more reliable number.
- Prices may not be adjusted for bonus shares or splits.
- The July 2022 – January 2024 price-floor period is excluded.
- It uses only price and volume information. **This is not investment advice.**

## AI usage disclosure
An AI assistant (Claude) was used for explaining concepts and outputs, drafting and debugging code, and suggesting wording. The student ran the code, made the decisions, and wrote the final interpretations.
