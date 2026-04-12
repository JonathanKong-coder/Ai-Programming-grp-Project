# Hong Kong Housing Price Prediction
## Final Project Report

### 1. Project Overview
This project predicts Hong Kong housing transaction prices using public data from `data.gov.hk`. The goal is to build a simple but useful machine learning pipeline that can clean the data, explore relationships with scatter graphs, train prediction models, and generate future price estimates.

We focused on a fully public-data workflow so the project is transparent, reproducible, and suitable for a university submission.

### 2. Objective
The main objectives of the project were to:

- use public housing market data from `data.gov.hk`
- clean and standardize the dataset for modelling
- explore price patterns using scatter graphs
- compare machine learning models for price prediction
- generate predictions for future years
- present the results in a clear and understandable way

### 3. Data Source
The project uses the following public dataset source:

- **Dataset page:** `https://data.gov.hk/en-data/dataset/hk-rvd-tsinfo_rvd-property-market-statistics`
- **Source file:** `https://www.rvd.gov.hk/datagovhk/1.2M.csv`

This is a Hong Kong public property market statistics dataset published through the government open data platform.

### 4. Data Preparation
The raw data was converted into a standard training table with these main fields:

- `transaction_date`
- `district`
- `property_type`
- `saleable_area_sqft`
- `price_hkd`

The pipeline performs the following preprocessing steps:

1. converts dates into a usable datetime format
2. removes records with missing or invalid values
3. keeps only positive saleable area and price values
4. sorts data chronologically for time-based evaluation
5. creates extra features such as:
   - `transaction_year`
   - `transaction_month`
   - `price_per_sqft`
   - `log_price_hkd`

This cleaning stage makes the dataset suitable for model training and future prediction.

### 5. Exploratory Data Analysis
Two scatter graphs were used to study the relationship between the features and price.

#### 5.1 Saleable Area vs Price
File: `reports/scatter_area_vs_price.png`

This graph shows the relationship between property size and transaction price. In general, larger properties tend to have higher prices. The scatter plot helps confirm that area is an important factor in pricing.

#### 5.2 Time vs Price
File: `reports/scatter_time_vs_price.png`

This graph shows how price changes over time. It helps reveal market movement across months and years. This is useful for checking whether the housing market is rising, falling, or staying stable over time.

### 6. Model Building
Two baseline regression models were trained and compared:

- Linear Regression
- Random Forest Regressor

The model uses the following input features:

- `district`
- `property_type`
- `saleable_area_sqft`
- `transaction_year`
- `transaction_month`

A time-based train/test split was used so that the model is evaluated on later data, which is more realistic for price forecasting.

### 7. Model Results
The final model comparison is shown below.

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Linear Regression | 239,379.96 | 279,084.51 | 0.0518 |
| Random Forest | 109,581.90 | 135,894.87 | 0.0217 |

The selected model was **Random Forest** because it achieved the lowest RMSE and the best overall prediction accuracy.

### 8. Prediction Performance
The test-set prediction sample shows that the model can estimate housing prices reasonably well, with small errors for most records.

Example prediction outputs are saved in:

- `reports/predictions.csv`

The report also includes a district-level error summary. This is useful because it shows whether the model performs better in some locations than others.

#### District-level error summary

| District | Observations | Mean Abs Error (HKD) | Mean Error % |
|---|---:|---:|---:|
| Hong Kong | 3 | 191,013.82 | 3.29% |
| Kowloon | 2 | 60,862.90 | 1.46% |
| New Territories | 3 | 60,629.31 | 1.53% |

From this summary, the model appears to perform better in Kowloon and the New Territories than in Hong Kong Island for the sample test period.

### 9. How Future-Year Predictions Are Made
The project includes a script for predicting future prices using the trained model.

#### Required input columns
Prepare a CSV file with the following fields:

- `transaction_date`
- `district`
- `property_type`
- `saleable_area_sqft`

#### Prediction command

```bash
PYTHONPATH=src python scripts/predict_future.py --input-csv data/processed/future_inputs.csv --project-root . --output-csv reports/future_predictions.csv
```

#### How it works
1. the input CSV is loaded
2. dates are validated and converted into year/month features
3. the saved model is loaded from `models/best_model.joblib`
4. the model predicts `predicted_price_hkd`
5. the results are saved to `reports/future_predictions.csv`

This allows the group to estimate prices for later years by supplying future dates and property details.

### 10. Limitations
Although the project works well as a university prototype, it still has some limitations:

- it uses public data only, so some important market drivers are missing
- policy changes, interest rates, and supply shocks are not directly included
- future predictions are strongest when the new data is similar to historical training data
- the model can improve further with more public datasets and richer features

### 11. Future Improvements
Possible next steps include:

- adding more public datasets from `data.gov.hk`
- introducing district trend features and rolling averages
- using walk-forward validation for stronger time-series testing
- trying more advanced models such as gradient boosting
- adding a small dashboard or web app for presentation

### 12. Conclusion
This project successfully built a public-data-based machine learning pipeline for Hong Kong housing price prediction. The workflow included data collection, cleaning, exploratory analysis with scatter graphs, model comparison, and future-year prediction.

Among the tested models, Random Forest performed best and was selected as the final model. The project is easy to reproduce, easy to explain, and suitable for a university submission. It also provides a clear foundation for future improvements if the team wants to continue developing it.

