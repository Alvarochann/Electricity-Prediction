# 24-Hour Electricity Consumption Forecasting with LSTM

An hourly time-series forecasting project that uses a Long Short-Term Memory (LSTM) neural network to predict the next 24 hours of electricity demand in the AEP region. The model receives the previous 168 hours (one week) of electricity consumption and predicts the following 24 hourly values in one forward pass.

**Name:** Alvaro Chandra  
**NIM:** 2802427536  
**Dataset:** [Hourly Energy Consumption — Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) (`AEP_hourly.csv`)

---

## 1. Introduction

Electricity demand changes over time. It is influenced by repeating patterns such as the hour of the day, the day of the week, and the time of year. Forecasting demand is useful for planning electricity generation, balancing supply and demand, and supporting operational decisions.

This project develops an LSTM-based time-series forecasting model for hourly electricity consumption. LSTM is a recurrent neural network architecture designed to learn patterns from sequential data. It is used here to learn temporal relationships from historical electricity-load observations.

### Project objective

The objective is to forecast **24 consecutive hours of electricity consumption** from the most recent **168 hours** of observations.

- **Input:** 168 hourly observations (the previous seven days).
- **Output:** 24 predicted hourly observations (the following day).
- **Target variable:** `AEP_MW`, electricity load measured in megawatts (MW).
- **Model:** A stacked LSTM followed by fully connected layers.
- **Evaluation:** Comparison with a seasonal-naive baseline that uses the load from 24 hours earlier for each target hour.

The model uses a direct multi-step, sequence-to-vector approach: it predicts all 24 future values at once instead of repeatedly feeding each prediction back into the model.

## 2. Case Description

### 2.1 Problem definition

This is a **univariate, multi-step time-series forecasting** problem. It is univariate because the model receives only the historical `AEP_MW` values. It is multi-step because it predicts 24 future time points for each input window.

For each training example, the notebook constructs the following relationship:

```text
Previous 168 hourly load values
              |
              v
        Stacked LSTM
              |
              v
     Dense prediction layers
              |
              v
Next 24 hourly load values
```

If an input window ends at time `t`, the model receives the 168 observations leading up to and including `t`, then predicts the load for `t+1` through `t+24`.

### 2.2 Forecasting approach

The project follows this pipeline:

1. Load the AEP hourly electricity-consumption data.
2. Resolve duplicate timestamps and fill missing hourly observations.
3. Explore the overall load pattern and its daily, weekly, and monthly seasonality.
4. Split the series chronologically into training, validation, and test sets.
5. Scale the data using the minimum and maximum values from the training period.
6. Transform the series into input-output windows of 168 and 24 hours.
7. Train a stacked LSTM model using the training windows and validation data.
8. Evaluate the model on the test set and compare it with a seasonal-naive baseline.
9. Save the trained model and generate a 24-hour forecast after the final available observation.

### 2.3 Baseline

The notebook compares the LSTM with a **seasonal-naive baseline**. For each forecasted hour, the baseline simply uses the electricity load recorded 24 hours before that target hour. This provides a simple daily-seasonality reference: the LSTM should perform better than this baseline to demonstrate that it has learned useful patterns beyond repeating the previous day's value.

## 3. Data Description

### 3.1 Dataset source

The project uses the **Hourly Energy Consumption** dataset published on Kaggle. Only the `AEP_hourly.csv` file is used.

| Attribute | Description |
|---|---|
| File | `AEP_hourly.csv` |
| Timestamp column | `Datetime` |
| Target column | `AEP_MW` |
| Frequency after preprocessing | Hourly |
| Measurement | Electricity load in megawatts (MW) |
| First timestamp | 2004-10-01 01:00:00 |
| Last timestamp | 2018-08-03 00:00:00 |

The notebook works with one chronological series. It does not use additional explanatory variables such as temperature, weather conditions, or holidays.

### 3.2 Data cleaning

The raw file contains **121,273 rows**. The notebook identifies **4 duplicated timestamps** and missing hourly points. The series is cleaned and converted to a regular hourly time index using the following operations:

- **Duplicate timestamps:** rows with the same `Datetime` are grouped and their `AEP_MW` values are averaged.
- **Hourly resampling:** the grouped series is resampled to an hourly frequency.
- **Missing observations:** missing values are filled with time-based linear interpolation. Forward-fill and backward-fill are also applied to ensure that no missing values remain at the boundaries.

After resampling, the processed series contains **121,296 hourly rows**, with **0 missing values**.

### 3.3 Descriptive statistics

The following statistics are produced by `load.describe()` after preprocessing:

| Statistic | `AEP_MW` (MW) |
|---|---:|
| Count | 121,296 |
| Mean | 15,499.2 |
| Standard deviation | 2,591.4 |
| Minimum | 9,581.0 |
| 25th percentile | 13,629.0 |
| Median (50th percentile) | 15,309.0 |
| 75th percentile | 17,200.0 |
| Maximum | 25,695.0 |

The first five processed observations are also checked in the notebook to confirm that the time index and load values are aligned at an hourly frequency.

### 3.4 Exploratory data analysis

The notebook investigates the series in two ways:

- A full time-series plot shows how hourly electricity load changes from 2004 to 2018.
- Grouped averages by hour of day, day of week, and month are used to inspect recurring patterns.

The grouped plots show daily, weekly, and monthly variation. For example, average load is lower during the early morning hours and rises during the day. Average weekend load is lower than most weekday averages in the displayed data. These recurring patterns motivate using a full week (168 hours) as the model's input window.

![Hourly electricity load over time](assets/hourly_load.png)

*Figure 1. Hourly electricity load in the AEP series from 2004 to 2018.*

![Daily, weekly, and monthly patterns](assets/seasonality_patterns.png)

*Figure 2. Average load grouped by hour of day, day of week, and month.*

### 3.5 Train, validation, and test split

The series is split **chronologically**, not randomly. This preserves the time order and prevents later observations from being used to train a model that is evaluated on earlier observations.

| Split | Date range | Number of hourly rows | Share (approximately) |
|---|---|---:|---:|
| Training | 2004-10-01 01:00 to 2014-06-08 19:00 | 84,907 | 70% |
| Validation | 2014-06-08 20:00 to 2016-07-05 21:00 | 18,194 | 15% |
| Test | 2016-07-05 22:00 to 2018-08-03 00:00 | 18,195 | 15% |

A min-max transformation is applied using only the training segment's minimum and maximum:

- Training minimum (`lo`): **9,669 MW**
- Training maximum (`hi`): **25,695 MW**

Validation and test values are transformed using those same training values. This avoids fitting the scaler on information from the validation or test periods. The notebook converts predictions back to MW before reporting the final evaluation metrics.

### 3.6 Window construction

The continuous series is transformed into supervised learning examples using a sliding window:

| Split | Input tensor | Target tensor |
|---|---|---|
| Training | `(84,716, 168, 1)` | `(84,716, 24)` |
| Validation | `(18,171, 168, 1)` | `(18,171, 24)` |
| Test | `(18,172, 168, 1)` | `(18,172, 24)` |

The dimensions mean:

- The first dimension is the number of examples.
- `168` is the number of historical hourly observations per example.
- `1` is the single input feature (`AEP_MW`).
- `24` is the number of future hourly values to predict.

Validation and test windows receive the preceding 168 hours as historical context. Those context values come from before the respective split boundary, while the target values remain within the relevant split. This lets the first forecast in each split use the most recent available history without using future targets as inputs.

## 4. Performance Analysis

### 4.1 Model architecture

The network is a sequential model consisting of two LSTM layers, dropout layers, and dense layers.

| Layer | Configuration | Output shape (excluding batch dimension) | Parameters |
|---|---|---:|---:|
| Input | 168 time steps, 1 feature | `(168, 1)` | — |
| LSTM 1 | 64 units, `return_sequences=True` | `(168, 64)` | 16,896 |
| Dropout | 0.2 | `(168, 64)` | 0 |
| LSTM 2 | 32 units | `(32)` | 12,416 |
| Dropout | 0.2 | `(32)` | 0 |
| Dense | 32 units, ReLU | `(32)` | 1,056 |
| Output Dense | 24 units | `(24)` | 792 |
| **Total** | | | **31,160** |

The first LSTM layer returns an output for every input time step, allowing the second LSTM layer to process the sequence representation. The second LSTM layer returns its final representation. The dense output layer has 24 units, one for each forecasted hour.

The model is compiled with:

- **Optimizer:** Adam, learning rate `0.001`.
- **Loss function:** Mean Squared Error (MSE).
- **Training metric:** Mean Absolute Error (MAE).
- **Dropout rate:** `0.2` in both dropout layers.

### 4.2 Training configuration

| Setting | Value |
|---|---:|
| Maximum epochs | 30 |
| Training batch size | 256 |
| Validation batch size | 512 |
| Random seed | 42 |
| Early stopping patience | 5 epochs |
| Learning-rate reduction factor | 0.5 |
| Learning-rate reduction patience | 2 epochs |
| Minimum learning rate | 0.00001 |

The training dataset is shuffled with a buffer of 20,000 windows. The validation dataset is not shuffled. `EarlyStopping` monitors validation loss and restores the best observed weights. `ReduceLROnPlateau` reduces the learning rate when the validation loss stops improving. The saved training log contains 27 completed epochs, fewer than the configured maximum of 30, due to the callbacks.

![Training and validation curves](assets/training_curves.png)

*Figure 3. Training and validation MSE loss and scaled-load MAE over the recorded epochs. Both metrics decrease and stabilize; the displayed curves do not show a large late-training divergence between training and validation.*

### 4.3 Test-set comparison

The LSTM predictions and seasonal-naive predictions are converted back to MW and evaluated on the test windows. The notebook reports four metrics:

| Metric | LSTM | Seasonal-naive baseline | Better result |
|---|---:|---:|---|
| MAE (MW) | **638.83** | 925.10 | LSTM |
| RMSE (MW) | **841.22** | 1,220.63 | LSTM |
| MAPE (%) | **4.33** | 6.23 | LSTM |
| R² | **0.89** | 0.76 | LSTM |

The LSTM improves on the baseline by approximately:

- **30.9% lower MAE**
- **31.1% lower RMSE**
- **30.5% lower MAPE**

The LSTM also has a higher R² score (0.89 compared with 0.76). Lower MAE, RMSE, and MAPE indicate smaller prediction errors, while a higher R² indicates a better fit relative to the mean-target reference. All four reported metrics favor the LSTM on this test set.

### 4.4 Error by forecast horizon

The notebook also calculates mean absolute error separately for each of the 24 forecast horizons. The LSTM's error increases as the forecast moves farther into the future, which is expected in multi-step forecasting. However, its plotted MAE remains below the seasonal-naive baseline for every forecast horizon.

![MAE by forecast horizon](assets/horizon_mae.png)

*Figure 4. Mean absolute error for each forecast lead time from 1 to 24 hours.*

### 4.5 Actual versus predicted load

For a more readable comparison, the notebook stitches non-overlapping 24-hour forecast blocks into a continuous series and plots the first 14 days of the test period. The forecast generally follows the repeating daily load pattern, although some peaks and rapid changes are not matched exactly.

![Actual versus predicted electricity load](assets/forecast_vs_actual.png)

*Figure 5. Actual load and LSTM day-ahead predictions for the first 14 days of the test period.*

### 4.6 Discussion and limitations

The results show that the LSTM learns useful patterns from the previous week's electricity usage and performs better than the selected seasonal-naive baseline on the available test period. The horizon plot also shows that longer lead times are more difficult, even though the LSTM remains better than the baseline in the saved experiment.

The current implementation has several limitations:

1. **Univariate input:** the model uses only historical `AEP_MW`. Weather, temperature, holidays, and other potential demand drivers are not included.
2. **Historical dataset:** the data ends on 2018-08-03. The sample forecast is therefore not a current operational forecast.
3. **No uncertainty interval:** the model returns point predictions, not prediction intervals or calibrated uncertainty estimates.
4. **Scaler persistence:** the notebook saves the Keras model as `lstm_aep.keras`, but the scaling values (`lo` and `hi`) are held in notebook variables. A deployment pipeline should persist these values with the model so incoming data can be scaled and predictions can be inverse-transformed consistently.
5. **Baseline scope:** the seasonal-naive comparison is a useful reference, but additional forecasting baselines and repeated experiments could provide a broader evaluation.

## 5. Coding

The code can be seen on [Answer.ipynb](https://colab.research.google.com/drive/1SjnFQ3Ov-KLEF0N55TnrdAntrTa_rtJy?usp=sharing) or in this repository.

---

## Conclusion

This project implements an LSTM model for 24-hour-ahead electricity-load forecasting using the previous 168 hours of AEP consumption data. On the saved test experiment, the LSTM outperforms the seasonal-naive baseline across MAE, RMSE, MAPE, and R². The notebook provides the complete preprocessing, training, evaluation, visualization, and forecasting workflow. Further work could test additional input features, more baselines, and uncertainty estimation.
