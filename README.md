# CS506 Final Project: Flight Delay and Cancellation Prediction

We study whether flight schedules and weather information can help predict arrival delays and cancellations for domestic flights departing from Boston Logan International Airport (BOS).

[Watch the presentation](https://youtu.be/cVJVDH-_V-c)

## How to Build and Run

Use **Python 3.12** for the reproduction environment. The required Python packages are listed in `requirements.txt`. The Makefile requires GNU Make. Windows users can use the Python commands below without installing Make.

Clone the repository and enter its directory:

```bash
git clone https://github.com/asher1371796-phy/CS506-Final-Project-Flight-Delay.git
cd CS506-Final-Project-Flight-Delay
```

On Linux or macOS, create and activate a separate environment, then run:

```bash
python3.12 -m venv .venv-repro
source .venv-repro/bin/activate
make install
make test
make run
```

On Windows PowerShell, the equivalent commands are:

```powershell
py -3.12 -m venv .venv-repro
.\.venv-repro\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-repro\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-repro\Scripts\python.exe run_project.py
```

`make run` calls `run_project.py`, which runs these steps in order:

1. Download raw data with `Raw_data_download.py`. Existing files in `Data/raw data` are reused.
2. Run the code cells in `Data_cleaning.ipynb`, saving the cleaned datasets in `Data`.
3. Run the code cells in `Modeling.ipynb` and generate the eight model figures in `figures`.
4. Run `Data_visiualization.ipynb` and save the five EDA images in the repository root, matching the links in this report.

The runner executes each notebook's Python cells in order using the current environment. It keeps model results in variables during the run, including `validation_results`, `validation_thresholds`, `selected`, `test_results`, and `test_predictions`. It does not export intermediate model results to CSV or rewrite the notebooks. The figure function uses those variables directly. Plots are saved without opening desktop windows during command-line runs.

To repeat only one stage after the required input data exists:

| Stage | Make command | Python command |
| --- | --- | --- |
| Download | `make download` | `python run_project.py --stage download` |
| Clean data | `make clean-data` | `python run_project.py --stage clean` |
| Model and generate model figures | `make model` | `python run_project.py --stage model` |
| Generate EDA figures | `make eda` | `python run_project.py --stage eda` |

For interactive use, select the same environment as the notebook kernel. Run cleaning before modeling, and run the EDA notebook after cleaning. Keep the notebooks and `generate_model_figures.py` in the repository root, and open that folder as the working directory.

## 1. Group Members

Mengkai Li

Yilin Lyu

Zhen Zheng

## 2. Project Description

We build separate models for arrival delay and cancellation. The schedule-only baseline models use airline, destination, month, day of week, and scheduled departure hour.

Our main weather approach learns from actual BOS weather on past flights. When predicting a future flight, it samples weather from earlier years and averages the model's scores. This represents typical seasonal conditions that could support booking-time decisions. It does not forecast the weather on a specific future date.

We also evaluate a separate setting using airport forecasts available six hours before departure. These results represent a later decision point and are reported separately.

## 3. Project Goals

### 3.1 Research Question

How well can schedule information predict arrival delays of at least 15 minutes and cancellations at BOS? Does historical-weather sampling improve either task, and what changes when a six-hour weather forecast is available?

### 3.2 Specific and Measurable Objectives

1. Build separate binary classifiers for delay and cancellation.
2. Compare logistic regression and decision trees against a majority-class baseline and schedule-only logistic regression.
3. Measure the value of historical-weather sampling and six-hour forecasts using the same flights within each task.
4. Select settings using 2025 validation F1, then report accuracy, precision, recall, F1, PR-AUC, average precision, and ROC-AUC on January–July 2026 flights.

## 4. Data Collection

### 4.1 BTS Flight Data

We collected 55 monthly files from the BTS Reporting Carrier On-Time Performance dataset, covering January 2022 through July 2026. Filtering for BOS departures produced 647,451 flight records.

The two tasks use different labels and eligible samples:

| Task | Positive label | Eligible flights | Positive cases |
| --- | --- | ---: | ---: |
| Arrival delay | `ArrDel15 = 1`: arrival at least 15 minutes late | 631,126 | 142,664 |
| Cancellation | `Cancelled = 1`: flight canceled | 647,451 | 14,576 |

The delay sample excludes canceled flights, diverted flights, and missing delay labels. The cancellation sample includes all flights with a valid cancellation label. Each sample contains both positive and negative cases.

The flight data starts in 2022; we did not run a comparison that includes the 2020–2021 pandemic years.

Data source: [BTS Flight Data](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ).

### 4.2 Historical Weather Data

We use BOS observations from the Iowa Environmental Mesonet (IEM) ASOS/AWOS archive. The downloader covers 1999 through July 2026. The historical prediction pool uses only 1999–2025; 2026 observations are excluded from model training and prediction inputs.

The four weather inputs are temperature in degrees Fahrenheit, relative humidity, wind speed in knots, and visibility in miles. For training flights, we match the latest observation at or before scheduled departure, up to 120 minutes earlier.

For prediction, we keep at most one historical observation per UTC hour and sample complete weather rows from the same local month and hour. Keeping each row together preserves the relationship between its four measurements. We use 1999–2024 weather for 2025 validation and 1999–2025 weather for 2026 testing.

Data source: [IEM Weather Data](https://mesonet.agron.iastate.edu/request/download.phtml?network=MA_ASOS).

### 4.3 Six-Hour Weather Forecasts

We download archived BOS Terminal Aerodrome Forecasts (TAFs) from IEM. For each flight, we select the latest forecast available at least six hours before scheduled departure and read the forecast period covering that departure.

The two inputs are forecast wind speed and an indicator for visibility below three miles. The parser reads prevailing conditions and excludes temporary and probability groups. Missing or unusable forecast values are handled by the training-set preprocessing rules.

TAF models use schedule features plus these two forecast inputs. They are separate from the models that average scores over historical weather.

Data source: [IEM Archived Text Products](https://mesonet.agron.iastate.edu/wx/afos/).

### 4.4 Data Cleaning & Preparation

We standardize text, convert dates and numeric fields, check duplicates, and handle scheduled times such as `2400` and daylight-saving transitions. A shared `FlightRowID` links flights, actual weather, and forecasts.

Schedule features are encoded as dummy variables. Missing numeric inputs are filled with training-set medians, and numeric inputs are standardized using training-set statistics. These rules are then applied to validation or test data.

The models use airline, destination, month, day of week, and scheduled departure hour. Distance remains in the cleaned data but is not a model input. Actual flight times and realized arrival delays are not predictors. Destination weather and destination traffic counts are not part of the current workflow.

## Exploratory Data Analysis

The exploratory plots use 2022–2025 flights. Delay rates were generally higher for later departures. Flights in the 10-mile-or-better visibility group had lower delay rates than those in the lower-visibility groups, although the pattern was not strictly increasing as visibility worsened.

![Arrival delay rate by scheduled hour, 2022–2025](04_hour.png)

![Arrival delay rate by actual visibility, 2022–2025](02_visibility.png)

These plots describe associations in past flights. They motivated the weather experiments, but they do not show that historical weather will improve future predictions. The other exploratory plots cover [month](01_month.png), [wind speed](03_wind.png), and [cancellation by visibility](05_cancellation_optional.png).

## Model Selection — 2025 Validation

### Models and Weather Inputs

Logistic regression provides a simple starting model. Decision trees can capture splits and interactions without specifying them in advance. Delays and cancellations are less common than normal flights, but they are the cases we want to detect. Both models use `class_weight="balanced"` to give these cases more weight during training.

| Setting | Training inputs | Prediction inputs | Models |
| --- | --- | --- | --- |
| Schedule only | Schedule features | Schedule features | Logistic regression |
| Historical weather | Schedule plus actual weather | Schedule plus sampled historical weather; average the scores | Logistic regression; decision tree |
| Six-hour TAF | Schedule plus archived forecasts | Schedule plus forecasts available by the six-hour cutoff | Logistic regression; decision tree |

The majority-class baseline predicts no delay or no cancellation. We also compare against schedule-only logistic regression to see whether weather adds useful information.

Logistic regression uses `C=1.0`, `solver="lbfgs"`, and `max_iter=500`. Decision trees test `max_depth` values of 3, 5, and 8. Both models use `random_state=42`. Historical-weather models compare 50 and 100 samples per local month/hour group, sampled with replacement. If a group has no observations, the code falls back to the same month, then the full historical pool.

### Training and Threshold Selection

| Stage | Flight period | Purpose |
| --- | --- | --- |
| Training | 2022–2024 | Fit models and preprocessing |
| Validation | 2025 | Select model settings and thresholds |
| Final training | 2022–2025 | Refit using the selected settings |
| Test | January–July 2026 | Evaluate on later flights |

We try thresholds from 0.05 to 0.95 in steps of 0.05 and choose the threshold with the highest validation F1. The test set is not used to choose thresholds or models. The selected model within each setting is shown below.

| Task | Setting | Selected model | Max depth | Weather samples | Threshold | Validation F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Delay | Schedule only | Logistic regression | — | — | 0.45 | 0.4395 |
| Delay | Historical weather | Logistic regression | — | 100 | 0.45 | 0.4399 |
| Delay | Six-hour TAF | Logistic regression | — | — | 0.45 | 0.4445 |
| Cancellation | Schedule only | Logistic regression | — | — | 0.70 | 0.0670 |
| Cancellation | Historical weather | Logistic regression | — | 100 | 0.65 | 0.0683 |
| Cancellation | Six-hour TAF | Decision tree | 3 | — | 0.65 | 0.1057 |

The main historical-weather models use logistic regression with 100 samples for both tasks. Their thresholds are 0.45 for delay and 0.65 for cancellation. See the [validation threshold comparison](figures/08_validation_threshold_comparison.png).

### Decision Tree Maximum Depth Comparison

The best tree depth depends on the task and weather setting. Among historical-weather trees, validation selected depth 8 for delay and depth 5 for cancellation, both with 50 samples. Among TAF trees, it selected depth 8 for delay and depth 3 for cancellation.

The [depth comparison](figures/03_decision_tree_depth_comparison.png) holds historical sampling at 100 observations to compare depths consistently. The table above uses the full search across both sample counts.

## Final Model Evaluation — 2026 Test

### Final Test Performance Metrics

The test sets contain 80,808 delay-eligible flights, including 19,693 delays, and 84,109 cancellation-eligible flights, including 3,064 cancellations. All thresholds below were fixed using validation data.

Results for the two main historical-weather models:

| Metric | Delay | Cancellation |
| --- | ---: | ---: |
| Accuracy | 0.5621 | 0.8754 |
| Precision | 0.3227 | 0.0898 |
| Recall | 0.7252 | 0.2647 |
| F1 | 0.4466 | 0.1341 |
| PR-AUC | 0.3789 | 0.0761 |
| Average precision (AP) | 0.3790 | 0.0761 |
| ROC-AUC | 0.6646 | 0.6818 |

Accuracy alone is misleading here. The majority-class baseline reaches 75.63% accuracy for delay and 96.36% for cancellation while detecting no positive cases.

### Weather Feature Comparison

The following table includes the baselines and both model families. Each tree uses the depth and sample count selected for that family on validation data.

| Task | Setting | Model | Test F1 | Test AP |
| --- | --- | --- | ---: | ---: |
| Delay | Majority class | Always predict no delay | 0.0000 | 0.2437 |
| Delay | Schedule only | Logistic regression | 0.4464 | 0.3789 |
| Delay | Historical weather | Logistic regression | 0.4466 | 0.3790 |
| Delay | Historical weather | Decision tree, depth 8 | 0.4234 | 0.3499 |
| Delay | Six-hour TAF | Logistic regression | 0.4492 | 0.3978 |
| Delay | Six-hour TAF | Decision tree, depth 8 | 0.4292 | 0.3251 |
| Cancellation | Majority class | Always predict no cancellation | 0.0000 | 0.0364 |
| Cancellation | Schedule only | Logistic regression | 0.1382 | 0.0787 |
| Cancellation | Historical weather | Logistic regression | 0.1341 | 0.0761 |
| Cancellation | Historical weather | Decision tree, depth 5 | 0.1282 | 0.0732 |
| Cancellation | Six-hour TAF | Decision tree, depth 3 | 0.1613 | 0.1011 |
| Cancellation | Six-hour TAF | Logistic regression | 0.2636 | 0.2303 |

![Schedule-only and historical-weather model comparison](figures/01_booking_model_comparison.png)

Historical weather made almost no difference for delay: F1 changed from 0.4464 to 0.4466. For cancellation, it reduced F1 from 0.1382 to 0.1341. These results do not show a useful improvement over schedule-only logistic regression from the historical sampling approach.

![Six-hour TAF model comparison](figures/02_taf_model_comparison.png)

TAF logistic regression reached delay F1 of 0.4492, with AP increasing to 0.3978. For cancellation, validation selected the depth-3 TAF tree, which reached test F1 of 0.1613. TAF logistic regression had a higher test F1 of 0.2636 at its validation-selected threshold of 0.80. This reversal shows that the validation ranking did not carry over to the test period; we keep the original validation-based selection.

### Precision–Recall Curves

The curves show the trade-off between finding more disruptions and generating more false alerts. Their reference lines show the positive-class rate: 24.37% for delay and 3.64% for cancellation.

![Booking-time precision–recall curves](figures/06_booking_precision_recall.png)

![Six-hour TAF precision–recall curves](figures/07_taf_precision_recall.png)

The notebook reports both PR-AUC, calculated with trapezoidal integration, and average precision (AP). They are different summaries and can differ substantially for trees with only a few distinct scores. We use AP in the comparison plots. For the constant-score baseline, AP equals the positive-class rate and ROC-AUC is 0.5.

### Arrival Delay Confusion Matrix

![Arrival delay confusion matrix](figures/04_arrival_delay_confusion_matrix.png)

The main historical-weather model identified 14,282 delays and missed 5,411. It correctly classified 31,137 flights without an arrival delay of at least 15 minutes and produced 29,978 false alerts. Its 72.52% recall comes with low precision: about 32% of alerts were correct.

### Cancellation Confusion Matrix

![Cancellation confusion matrix](figures/05_cancellation_confusion_matrix.png)

The main historical-weather model identified 811 cancellations and missed 2,253. It correctly classified 72,821 non-canceled flights and produced 8,224 false alerts. It found about 26% of cancellations, and only about 9% of its alerts were correct.

## Limitations and Conclusion

Historical weather captures typical seasonal conditions, so it cannot identify an unexpected storm on a particular date. It also overlaps with month and hour features already in the schedule-only model. In this test period, sampling historical weather added little value.

The cancellation rate rose from 1.68% in validation to 3.64% in testing. The test period also covers only January–July, while validation covers a full year. These differences limit direct comparisons across years. We have not estimated uncertainty around the metric differences.

TAF uses information available closer to departure. Its parser covers only selected forecast conditions, and the data does not record when a cancellation was announced. We therefore cannot confirm that every cancellation was still unknown at the six-hour cutoff.

Overall, schedule information provides a useful baseline, while the current historical-weather method offers little additional benefit. TAF results are more promising for cancellation, but false alerts and changes across years remain important limits.

## Testing and Contributing

Run the automated tests with:

```bash
make test
```

The five tests in `tests/test_workflow.py` run the relevant code from the actual notebooks on small synthetic datasets. They check task-specific label filtering, train/validation/test date boundaries, the 120-minute actual-weather window, historical-weather year cutoffs, and the six-hour forecast cutoff and forecast expiry. They do not download data or fit models.

The workflow in `.github/workflows/tests.yml` installs the dependencies and runs the same tests with Python 3.12 on Ubuntu for pushes and pull requests. It can also be started manually from the Actions tab. These tests check the data rules; they do not establish the reported full-data model scores.

Without Make, run `python -m unittest discover -s tests -v` in the project environment.

The notebooks also check unique flight IDs, one-to-one joins, historical-weather year cutoffs, duplicate weather hours, and forecast availability before the six-hour cutoff.

To contribute, work on a branch and describe the change in a pull request. Run the tests, rerun any affected notebooks, and update the figures and README if the results change. Keep model and threshold selection on the validation set.

