# Drowsiness Model

In this part I train a model that tells if a driver is drowsy from the features of the last minute.
The features come from the `feature_extraction` folder (48 people from UTA-RLDD).

------------------------------------------

## Steps

### Compare every person with his own normal
Every person blinks and moves in his own way, so the same number can be normal for one person and drowsy for another.
The normal of every person is the average of his first 5 minutes in the alert video.
For every feature I add a column with the change from his normal, so the model gets 26 numbers (13 features + 13 changes).
The live program does the same with the first 5 minutes of driving.

### Split by person
The test people are never seen in training, like a new driver.
The cross validation inside the grid search is split by person too (GroupKFold).

### Models
Logistic Regression, SVM, Decision Tree and XGBoost, every model with a grid search on balanced accuracy,
so alert and drowsy count the same and the model can't win by calling everyone drowsy.

### Average of the last 5 predictions
One prediction every 30 seconds, and the decision is the average of the last 5 (about 2.5 minutes).
Drowsiness does not come and go in one minute, so this removes a lot of wrong alarms.

### Test on every person alone
A test of 10 people changes a lot with who is in the test,
so every person is tested alone (train on the other 47) and the final model is chosen from this test.

------------------------------------------

## Results

Test on every person alone (48 people), with the average of the last 5 predictions:

| Model | Accuracy | Alert correct | Drowsy correct |
|---|---|---|---|
| XGBoost | 88.1% | 90.0% | 87.1% |
| Decision Tree | 79.3% | 70.1% | 84.2% |
| SVM | 79.1% | 81.1% | 78.0% |
| Logistic Regression | 77.1% | 90.0% | 70.1% |

### In this data, XGBoost is the best model on alert and drowsy together
### In this data, comparing every person with his own normal was the biggest improvement, about 10% more accuracy in my tests

------------------------------------------

## Files

- `train_model_final.ipynb` , training and testing of all the models (needs `features.csv` from `feature_extraction` next to it)
- `drowsiness_model.pkl` , the final XGBoost model trained on all 48 people

The model needs the same libraries versions it was trained with: `scikit-learn==1.9.1` and `xgboost==3.4.1`.
