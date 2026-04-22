#!/usr/bin/env python
# coding: utf-8

# #  House Price Prediction using Linear Regression
# 
# ##  Objective:
# - Build a Linear Regression model to predict house prices
# - Perform preprocessing
# - Interpret model coefficients
# - Evaluate using R² and MSE

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# ## 1.Load Dataset

# In[2]:


df = pd.read_csv("house Prediction Data Set.csv")
df.head()


# ## 2.Basic EDA

# In[3]:


print(df.info())
print(df.describe())

# Check missing values
print("\nMissing Values:\n", df.isnull().sum())


# ## 3.Handle Missing Values

# In[4]:


# Fill missing values with median
df = df.fillna(df.median(numeric_only=True))


# ## 4.Encode Categorical Data

# In[5]:


df = pd.get_dummies(df, drop_first=True)

print("After Encoding Shape:", df.shape)


# ## Correlation Heatmap

# In[6]:


plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()


# ## 5.Define Features & Target
# 

# In[7]:


target = df.columns[-1]  # assuming last column is target

X = df.drop(columns=[target])
y = df[target]

print("Target Variable:", target)


# ## 6.Train-Test Split
# 

# In[8]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# ## 7.Build Pipeline & Train Model

# In[9]:


pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

pipeline.fit(X_train, y_train)

print("Model Training Completed ✅")


# ## 8.Make Predictions

# In[10]:


y_pred = pipeline.predict(X_test)


# ## 9.Evaluate Model

# In[11]:


r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("R² Score:", round(r2, 4))
print("Mean Squared Error:", round(mse, 4))


# ## Model Comparison

# In[12]:


from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor()
}

print("📊 Model Comparison:\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    
    print(f"{name}")
    print("R2:", round(r2_score(y_test, pred),4))
    print("MSE:", round(mean_squared_error(y_test, pred),4))
    print("-"*30)


# ## 10.Actual vs Predicted Plot

# In[13]:


plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.show()


# ## 11.Residual Analysis

# In[14]:


residuals = y_test - y_pred

plt.figure(figsize=(6,4))
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.show()


# ## 12.Feature Importance

# In[15]:


coefficients = pipeline.named_steps['model'].coef_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": coefficients
}).sort_values(by="Coefficient", ascending=False)

feature_importance.head(10)


# ## 13.Feature Importance Plot

# In[16]:


plt.figure(figsize=(12,8))
sns.barplot(x="Coefficient", y="Feature", data=feature_importance.head(10))
plt.title("Top Influential Features")
plt.show()


# ## 14.Custom Prediction

# In[17]:


sample = X_test.iloc[0:1]
prediction = pipeline.predict(sample)

print("Sample Prediction:", prediction[0])
print("Actual Value:", y_test.iloc[0])


# ✔ Used Pipeline for cleaner workflow  
# ✔ Applied feature scaling  
# ✔ Performed residual analysis  
# ✔ Visualized feature importance  
# ✔ Built reusable prediction system  

# ## End-to-End Machine Learning Project with Model Comparison & Feature Analysis
