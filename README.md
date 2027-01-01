
# Credit Risk Modeling & Portfolio Analytics

## Project Overview

An end-to-end credit risk modeling project that predicts
next-month credit card default probability and translates
model outputs into customer risk segmentation, monitoring
strategies, and portfolio expected loss simulations.

The project combines traditional credit scorecard
methodology with machine learning, statistical model
validation, explainable AI, and interactive visualization.

## Key Results

- Developed predictive models using 30,000 credit card
  customer records.
- Achieved a holdout AUC of 0.7888 and KS statistic of
  44.07% using XGBoost.
- Demonstrated a statistically significant paired
  bootstrap AUC improvement over logistic regression.
- Identified 53.81% of actual defaults by flagging
  20.73% of holdout customers, achieving 2.60x lift.
- Identified that high and very-high-risk customers
  represent 20% of the validation population but
  contribute 50.53% of simulated expected losses.
- Developed an interactive Streamlit dashboard for
  model evaluation and portfolio risk analysis.

## Dataset

Source: [UCI Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

- 30,000 credit card customers in Taiwan
- Six months of billing and repayment history
- Overall default rate: 22.12%
- Target: Default in the following month
- Stratified train/validation/test split: 60%/20%/20%
- Random seed: 42

## Modeling Framework

### 1. Exploratory Data Analysis

- Target distribution and class imbalance
- Repayment status and default behavior
- Credit limit and utilization analysis
- Feature distributions and correlations

### 2. Feature Engineering and Selection

- Recent and historical delinquency indicators
- Credit utilization ratios
- Payment behavior indicators
- Balance change ratios
- Weight of Evidence (WOE)
- Information Value (IV)
- Correlation and VIF analysis

Binning and WOE mappings were derived from the training
population to avoid validation and test leakage.

### 3. Traditional Credit Scorecard

- WOE-transformed logistic regression
- Alternative model specification comparison
- Coefficient direction and significance evaluation
- Points-to-double-the-odds (PDO) score scaling
- Additive scorecard implementation
- Score distribution and default-rate analysis

Scorecard scaling:
- Base score: 600
- Good-to-bad odds: 20:1
- PDO: 50

### 4. Machine Learning Models

- Random Forest
- XGBoost
- Randomized hyperparameter search
- Stratified cross-validation
- Permutation feature importance
- SHAP global and individual model explanations

### 5. Model Validation

- ROC-AUC, KS, Gini and average precision
- Brier score and log loss
- Probability calibration curves
- Out-of-fold Platt calibration comparison
- Paired bootstrap confidence intervals
- Population Stability Index (PSI)
- Demographic subgroup performance evaluation

### 6. Credit Risk Strategy

- Capacity-constrained monitoring thresholds
- Cumulative default capture and lift analysis
- Customer risk segmentation
- Expected loss simulation using PD, LGD and EAD proxy
- Portfolio loss concentration analysis
- Hypothetical stress testing

## Holdout Model Performance

| Model | AUC | KS | Gini | Brier | Log Loss |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7697 | 0.4284 | 0.5393 | 0.1355 | 0.4336 |
| Random Forest | 0.7867 | 0.4324 | 0.5734 | 0.1324 | 0.4234 |
| XGBoost | 0.7888 | 0.4407 | 0.5776 | 0.1318 | 0.4221 |

XGBoost was selected as the preferred predictive model,
while logistic regression was retained as the
interpretable credit scorecard benchmark.

The paired bootstrap mean AUC improvement of XGBoost
over logistic regression was 0.0190, with a 95%
confidence interval of (0.0132, 0.0246).

## Risk Monitoring Strategy

Using the frozen validation-derived XGBoost threshold:

| Metric | Holdout Result |
|---|---:|
| Customers flagged | 20.73% |
| Default capture rate | 53.81% |
| Flagged population default rate | 57.40% |
| False positive rate | 11.34% |
| Lift | 2.60x |

![Cumulative Gains and Lift](reports/cumulative_gains_lift.png)

## Portfolio Risk Segmentation

| Risk Tier | Population Share | Observed Default Rate |
|---|---:|---:|
| Low | 50% | 9.53% |
| Moderate | 30% | 21.11% |
| High | 15% | 49.11% |
| Very High | 5% | 73.00% |

Risk tiers were developed and evaluated on the validation
population.

![Portfolio Loss Concentration](reports/portfolio_loss_concentration.png)

## Expected Loss and Stress Testing

Expected loss is simulated using:

EL = PD × LGD × EAD

The analysis uses positive outstanding statement balances
as an exposure proxy and hypothetical LGD assumptions.

| Scenario | LGD | Simulated Expected Loss |
|---|---:|---:|
| Baseline | 60% | NT$37.47M |
| Moderate Stress | 70% | NT$54.64M |
| Severe Stress | 80% | NT$73.76M |

![Stress Testing](reports/expected_loss_stress_test.png)

## Interactive Dashboard

The Streamlit dashboard includes four analytical modules:

1. Model Performance
2. Monitoring Strategy
3. Risk Segmentation
4. Portfolio Expected Loss and Stress Testing

The dashboard uses aggregate model evaluation outputs
and does not require customer-level prediction files.

## Repository Structure

- `notebooks/`: Complete modeling and validation workflow
- `data/`: Locally generated datasets
- `models/`: Model configurations and local fitted models
- `reports/`: Aggregate analytical outputs and figures
- `app.py`: Interactive Streamlit dashboard
- `requirements.txt`: Python dependencies

## Installation and Reproduction

Python 3.10 was used for this project.

Create and activate a virtual environment, then install:

```bash
python -m pip install -r requirements.txt
```

On macOS, XGBoost may additionally require OpenMP:

```bash
brew install libomp
```

Run notebooks 01 through 06 sequentially to reproduce
the modeling pipeline and generate the analytical reports.

Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Technical Stack

Python, Pandas, NumPy, Scikit-learn, Statsmodels,
XGBoost, SHAP, SciPy, Matplotlib, Seaborn,
Plotly, Streamlit, Jupyter, Git and GitHub.

## Model Limitations

- The dataset represents a single historical period
  and does not support out-of-time validation.
- PSI analysis measures cross-sample stability, not
  long-term population drift.
- Actual EAD and LGD observations are unavailable.
  Expected losses and stress scenarios are illustrative.
- Exclusion of demographic characteristics does not
  guarantee fair model outcomes.
- Monitoring thresholds have not been optimized using
  actual intervention costs or recovery outcomes.
- The project is for educational and portfolio
  demonstration purposes, not production lending decisions.
