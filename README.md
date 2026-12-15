## Dataset
Kaggle "Food Delivery Dataset" (about 43,000 orders). Features used: distance (calculated
from GPS coordinates), preparation time, traffic, weather, order type (from order hour),
rider age and rider rating.

## Definition of "delay"
An order is **delayed** if delivery time is more than 30 minutes. (The dataset has no
promised time, so I chose this rule.)

## Results (20% test set, 8,670 orders)

### Delivery time (regression)
| Model | MAE (min) | RMSE (min) | R2 |
|---|---|---|---|
| Linear Regression (baseline) | 5.28 | 6.70 | 0.48 |
| Random Forest | 3.90 | 4.95 | 0.72 |

### Delay risk (classification)
| Model | Accuracy | Delayed precision | Delayed recall | Delayed F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.87 | 0.82 | 0.72 | 0.77 |
| Random Forest | 0.90 | 0.81 | 0.88 | 0.84 |

## Dashboard
![Low risk example](images/dashboard_low.png)
![High risk example](images/dashboard_high.png)

## Charts
![Data exploration](images/01_eda.png)
![What drives delivery time](images/02_time_importance.png)
![Delay model confusion matrix](images/03_confusion_matrix.png)

## What I learned
- Random Forest beat the linear baselines on real data, because delivery time depends on
  non-linear combinations of traffic, distance and rider factors.
- About 30% of orders are delayed, so I judged the classifier on precision, recall and
  F1, not only accuracy.
- For delay prediction, recall matters: catching late orders early is more useful than
  avoiding a few false alarms. Random Forest caught 88% of delayed orders.
- I avoided data leakage by never using the actual delivery time as a feature of the
  delay model.
- Cleaning real data (spaces, "NaN" text, GPS errors, impossible values) took more
  effort than training the models.

## Limitations
- The delay label is based on a 30-minute threshold I chose, and it is derived from the
  delivery time, so the classifier mostly learns the same patterns as the regression.
- The model uses only 7 inputs. Columns such as multiple deliveries, festivals and
  vehicle condition are not used yet (future work).