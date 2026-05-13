import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the dataset

housing = pd.read_csv("housing.csv")

# 2. Create a stratified test based on income category and work on the copy of training dataset

housing["income_cat"] = pd.cut(housing["median_income"], bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf], labels=[1, 2, 3, 4, 5])

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_index = housing.loc[train_index].drop("income_cat", axis=1)
    strat_test_index = housing.loc[test_index].drop("income_cat", axis=1)

housing = strat_train_index.copy()

# 3. Separate Features and Labels

housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# 4. Separate numerical and categorical columns

num_attributes = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attributes = ["ocean_proximity"]

# 5. Creating Pipeline: Numerical Pipeline and Categorical Pipeline

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes)
])

# 6. Transform the data

housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)

# 7. Model Selection: Linear Regression

linear_reg = LinearRegression()
linear_reg.fit(housing_prepared, housing_labels)
linear_pred = linear_reg.predict(housing_prepared)
linear_rmse = root_mean_squared_error(housing_labels, linear_pred)
print(f"The root mean squared error for linear regression is: {linear_rmse}")
# Cross Validation Score for Linear Regression
linear_rmses = -cross_val_score(
    linear_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(f"\nCross-Validation Performance of Linear Regression is {pd.Series(linear_rmses).describe()}")

# Desicion Tree Regressor

decision_reg = DecisionTreeRegressor()
decision_reg.fit(housing_prepared, housing_labels)
decision_pred = decision_reg.predict(housing_prepared)
decision_rmse = root_mean_squared_error(housing_labels, decision_pred)
print(f"The root mean squared error for decision tree regressor is {decision_rmse}")
# Cross Validation Score for decision tree regressor
decision_rmses = -cross_val_score(
    decision_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv = 10
)
print(f"\nCross-validation Performance of Decision Tree:{pd.Series(decision_rmses).describe()}")

# Random Forest Regressor

random_reg = RandomForestRegressor()
random_reg.fit(housing_prepared, housing_labels)
random_pred = random_reg.predict(housing_prepared)
random_rmse = root_mean_squared_error(housing_labels, random_pred)
print(f"The root mean squared error for random tree regressor is {random_rmse}")
# Cross Validation Score for Random Forest regressor
random_rmses = -cross_val_score(
    random_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(f"\nCross-Validation Score of Random Forest Regressor is {pd.Series(random_rmses).describe()}")