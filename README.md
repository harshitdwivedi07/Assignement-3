# Salary Prediction using Polynomial Regression

**Harshit Dwivedi**

## Objective
Estimate an employee's salary from their position level using Polynomial
Regression, since the relationship between level and salary is non-linear.

## Dataset Link
Position Salaries Dataset (Kaggle):
https://www.kaggle.com/datasets/akram24/position-salaries

## Libraries Used
- pandas
- numpy
- scikit-learn
- matplotlib

## Methodology
1. Loaded the dataset, identified Level as the input feature and Salary as
   the target variable, and reviewed dataset info and summary statistics.
2. Checked for missing values (none found), selected Level as X and Salary
   as y, and split the data 80/20 into training and test sets. Note: the
   dataset has only 10 rows, so the test set is very small (2 records).
3. Transformed the input feature into polynomial terms up to degree 3 using
   PolynomialFeatures, trained a Linear Regression model on the transformed
   features, and generated predictions on the test set.
4. Evaluated the model using MAE, MSE, and R2 Score, and plotted the
   original data points alongside the fitted polynomial curve.

## Results
| Metric | Value |
|--------|-------|
| MAE | 70,635.25 |
| MSE | 6,263,853,282.86 |
| R2 Score | 0.8763 |

**Observations:**
1. The degree-3 polynomial curve tracks the steep rise in salary at higher
   position levels much better than a straight line could.
2. With only 10 data points and a 2-record test split, the evaluation
   metrics are highly sensitive to which specific points end up in the test
   set.
3. The curve fits the training points closely, which also raises the risk
   of overfitting given how small the overall dataset is.

## Conclusion
This project used Polynomial Regression (degree 3) to model the non-linear
relationship between an employee's position level and their salary. The
resulting curve tracked the sharp rise in salary at senior position levels
far more closely than a straight line would, and the evaluation metrics
confirmed a strong fit on the limited test data. The key difference between
Linear and Polynomial Regression is that Linear Regression fits a single
straight line to the data, assuming a constant rate of change, while
Polynomial Regression fits a curve by adding higher-degree terms of the
input feature, allowing it to capture non-linear patterns such as the
accelerating salary growth seen here. The main advantage of Polynomial
Regression for this dataset is its ability to represent that curved,
accelerating relationship between level and salary, which a plain linear
model would consistently underestimate at the higher end and overestimate
at the lower end of the position range.
