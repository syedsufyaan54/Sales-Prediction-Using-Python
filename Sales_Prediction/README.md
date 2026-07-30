# 📊 Sales Prediction Using Python

## CodSoft Data Science Internship

### Task 4

**Name:** Syed Sufyaan

---

## Project Description

Sales prediction is one of the most important applications of Machine Learning in business. The objective of this project is to build a predictive model that estimates product sales based on advertising expenditures across different marketing platforms such as TV, Radio, and Newspaper.

In this project, the dataset is explored using Exploratory Data Analysis (EDA), followed by data preprocessing and visualization. A Linear Regression model is trained to understand the relationship between advertising budgets and product sales. Finally, the model is evaluated using various regression metrics and used to predict future sales.

This project demonstrates a complete Machine Learning workflow for solving a real-world regression problem using Python.
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib

%matplotlib inline
df = pd.read_csv("../dataset/Advertising.csv")

df.head()
df.head()
df.columns
df = pd.read_csv("../dataset/advertising.csv")

df.head()
df.shape
df.info()
df.describe()
df.isnull().sum()
df.columns
sns.pairplot(df)
plt.show()
plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="Blues"
)

plt.title("Correlation Heatmap")

plt.show()
plt.figure(figsize=(6,4))

sns.histplot(df["Sales"], kde=True)

plt.title("Sales Distribution")

plt.show()
plt.figure(figsize=(6,4))

sns.scatterplot(
    x="TV",
    y="Sales",
    data=df
)

plt.title("TV Advertising vs Sales")

plt.show()
plt.figure(figsize=(6,4))

sns.scatterplot(
    x="Radio",
    y="Sales",
    data=df
)

plt.title("Radio Advertising vs Sales")

plt.show()
plt.figure(figsize=(6,4))

sns.scatterplot(
    x="Newspaper",
    y="Sales",
    data=df
)

plt.title("Newspaper Advertising vs Sales")

plt.show()
X = df.drop("Sales", axis=1)

y = df["Sales"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

y_pred
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, y_pred)

print("Mean Absolute Error :", mae)
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, y_pred)

print("Mean Squared Error :", mse)
import numpy as np

rmse = np.sqrt(mse)

print("Root Mean Squared Error :", rmse)
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)

print("R² Score :", r2)
results = pd.DataFrame({
    "Actual Sales": y_test,
    "Predicted Sales": y_pred
})

results.head(10)
plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.show()
import joblib

joblib.dump(model, "../outputs/sales_prediction_model.pkl")

print("Model Saved Successfully!")
df.to_csv("../outputs/cleaned_sales_data.csv", index=False)
sample = [[230.1, 37.8, 69.2]]

prediction = model.predict(sample)

print("Predicted Sales :", prediction[0])
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.coef_
})

importance
plt.figure(figsize=(8,5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.title("Feature Importance")

plt.show()
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.coef_
})

importance
plt.figure(figsize=(8,5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")

plt.show()
type(model)
print(model)
import joblib

joblib.dump(model, "../outputs/sales_prediction_model.pkl")

print("Model saved successfully!")
df.to_csv("../outputs/cleaned_sales_data.csv", index=False)

print("Dataset saved successfully!")
results.to_csv("../outputs/predicted_sales.csv", index=False)

print("Predictions saved successfully!")