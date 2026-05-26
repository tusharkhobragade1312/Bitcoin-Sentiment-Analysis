# %%
# %% 📦 Import Libraries
import pandas as pd
import numpy as np
from pymongo import MongoClient
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import xgboost as xgb
from xgboost import XGBClassifier, XGBRegressor
from imblearn.over_sampling import SMOTE
from collections import Counter

# %%
# %% Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["bitcoin_data"]
collection = db["merged"]

# %%
# Load to DataFrame
df = pd.DataFrame(list(collection.find()))
df['price_usd'] = df['bitcoin'].apply(lambda x: x.get('usd') if isinstance(x, dict) else None)
df['created_at'] = pd.to_datetime(df['created_at'], format='%d/%m/%y %H:%M', errors='coerce')
df.dropna(subset=['price_usd', 'created_at'], inplace=True)
df.sort_values('created_at', inplace=True)

# %%
# %% 🎯 Create Binary Target for Classification
df['next_price'] = df['price_usd'].shift(-1)
df['price_up'] = (df['next_price'] > df['price_usd']).astype(int)
df.dropna(subset=['next_price'], inplace=True)

# %%
# %% 📊 Classification Model: Predict if Price Goes Up
X_cls = df[['predicted_sentiment']].copy()
y_cls = df['price_up']

# %%
print("Class distribution:\n", y_cls.value_counts())
print("Data shape:", X_cls.shape)


# %%
# %% 🧪 Split Data for Classification
X_train, X_test, y_train, y_test = train_test_split(X_cls, y_cls, test_size=0.2, stratify=y_cls, random_state=42)


# %%
# %% 🔁 Apply SMOTE to Balance Classes
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
# print("✅ Resampled class distribution:", Counter(y_resampled))


# %%
# %% Resampled class distribution
print("✅ Resampled class distribution:", Counter(y_resampled))


# %%
# %% Calculate scale_pos_weight for imbalanced data
counter = Counter(y_resampled)
scale_pos_weight = counter[0] / counter[1]

# %%
# # %% 🔍 Hyperparameter Tuning with GridSearchCV
# param_grid = {
#     'learning_rate': [0.01, 0.05, 0.1],
#     'max_depth': [6, 7, 8],
#     'n_estimators': [500, 700, 1000],
#     'subsample': [0.8, 0.9],
#     'colsample_bytree': [0.8, 0.9],
#     'scale_pos_weight': [0.7, 1, 1.2],
#     'reg_lambda': [1, 1.5, 2],
#     'reg_alpha': [0.2, 0.5],
# }

# grid_search = GridSearchCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
#                            param_grid, cv=5, n_jobs=-1, verbose=1)
# grid_search.fit(X_resampled, y_resampled)

# print("🌟 Best parameters:", grid_search.best_params_)
# best_model = grid_search.best_estimator_
# best_model.fit(X_resampled, y_resampled)


# %%
from xgboost import XGBClassifier

clf = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    learning_rate=0.015,
    max_depth=6,
    n_estimators=500,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.1,
    min_child_weight=3,
    scale_pos_weight=0.7,       # now favoring class 0
    reg_lambda=1,
    reg_alpha=0.2,
    random_state=42
)

clf.fit(X_resampled, y_resampled)


# %%
# %% 📈 Predict and Evaluate Classification
y_probs = clf.predict_proba(X_test)[:, 1]
y_pred_custom = (y_probs > 0.3).astype(int)
print("\n📈 Classification Report:")
print(classification_report(y_test, y_pred_custom, zero_division=0))


# %%
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import numpy as np

# 🚀 Faster Stratified Split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42
)

# 🔍 Compact param space
param_dist = {
    'learning_rate': [0.05, 0.1],
    'max_depth': [4, 6],
    'n_estimators': [100, 300],
    'subsample': [0.8],
    'colsample_bytree': [0.8],
    'scale_pos_weight': [1, len(y_train[y_train == 0]) / len(y_train[y_train == 1])],
    'reg_lambda': [1, 1.5],
    'reg_alpha': [0.2],
}

# ⚡ Faster Search
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
search = RandomizedSearchCV(
    xgb, param_distributions=param_dist, n_iter=10,
    scoring='f1_weighted', cv=3, n_jobs=-1, verbose=1, random_state=42
)

search.fit(X_train, y_train)

print("✅ Best params:", search.best_params_)

# 📊 Final Evaluation
best_model = search.best_estimator_
y_pred = best_model.predict(X_test)

print("📈 Classification Report:")
print(classification_report(y_test, y_pred, digits=4))


# %%
# # Import necessary libraries
# from sklearn.model_selection import GridSearchCV
# from xgboost import XGBClassifier

# # Define the parameter grid for tuning
# param_grid = {
#     'learning_rate': [0.01, 0.05, 0.1],
#     'max_depth': [6, 7, 8],
#     'n_estimators': [500, 700, 1000],
#     'subsample': [0.8, 0.9],
#     'colsample_bytree': [0.8, 0.9],
#     'scale_pos_weight': [0.7, 1, 1.2],
#     'reg_lambda': [1, 1.5, 2],
#     'reg_alpha': [0.2, 0.5],
# }

# # Initialize GridSearchCV with XGBClassifier and parameter grid
# grid_search = GridSearchCV(XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
#                            param_grid, cv=5, n_jobs=-1, verbose=1)

# # Fit GridSearchCV to the resampled data
# grid_search.fit(X_resampled, y_resampled)

# # Print the best parameters found by GridSearchCV
# print("Best parameters:", grid_search.best_params_)

# # If you want to use the best model for prediction, you can access it like this:
# best_model = grid_search.best_estimator_

# # Now you can fit the best model to the entire training data and use it for predictions
# best_model.fit(X_resampled, y_resampled)


# %%
# %% 📉 Regression Features & Target
df['hour'] = df['created_at'].dt.hour
df['day_of_week'] = df['created_at'].dt.dayofweek
df['price_previous_hour'] = df['price_usd'].shift(1)
df['price_next_hour'] = df['price_usd'].shift(-1)
df['sentiment'] = df['predicted_sentiment']
df.dropna(inplace=True)

X_reg = df[['sentiment', 'hour', 'price_previous_hour', 'day_of_week']]
y_reg = df['price_next_hour']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)


# %%
# %% 🧠 Train XGBoost Regressor
reg = XGBRegressor(objective='reg:squarederror', eval_metric='rmse')
reg.fit(X_train_reg, y_train_reg)


# %%
# %% 📏 Evaluate Regression
y_pred_reg = reg.predict(X_test_reg)
mae = mean_absolute_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
print("\n🧾 Regression Evaluation:")
print("MAE:", mae)
print("RMSE:", rmse)


# %%
# # Evaluation
# print("📈 Classification Report:")
# print(classification_report(y_test, y_pred_custom, zero_division=0))

# %%
# # %% 📉 Regression Model: Predict Next Hour Price
# df['hour'] = df['created_at'].dt.hour
# df['day_of_week'] = df['created_at'].dt.dayofweek
# df['price_previous_hour'] = df['price_usd'].shift(1)
# df['price_next_hour'] = df['price_usd'].shift(-1)  # Regression target
# df['sentiment'] = df['predicted_sentiment']
# df.dropna(inplace=True)

# X_reg = df[['sentiment', 'hour', 'price_previous_hour', 'day_of_week']]
# y_reg = df['price_next_hour']

# X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# reg = xgb.XGBRegressor(objective='reg:squarederror', eval_metric='rmse')
# reg.fit(X_train_reg, y_train_reg)


# %%
# # Evaluate regression
# y_pred_reg = reg.predict(X_test_reg)
# mae = mean_absolute_error(y_test_reg, y_pred_reg)
# rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
# print("\n🧾 Regression Evaluation:")
# print("MAE:", mae)
# print("RMSE:", rmse)


# %%
# %% 📊 Plot Actual vs Predicted Prices
plt.figure(figsize=(10, 5))
plt.plot(y_test_reg.values[:100], label='Actual Price', marker='o')
plt.plot(y_pred_reg[:100], label='Predicted Price', marker='x')
plt.title('Actual vs Predicted Bitcoin Prices (First 100 Test Samples)')
plt.xlabel('Sample Index')
plt.ylabel('Price in USD')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
# %% 🔮 Predict Function
def predict_next_price(hour, sentiment, previous_price):
    input_data = pd.DataFrame([[sentiment, hour, previous_price, hour % 7]],
                              columns=['sentiment', 'hour', 'price_previous_hour', 'day_of_week'])
    predicted_price = reg.predict(input_data)[0]

    if predicted_price > previous_price:
        recommendation = "✅ Based on the prediction, it might be a good time to invest."
    else:
        recommendation = "❌ The predicted price is lower. You might want to wait before investing."

    return f"\n💰 Predicted next hour Bitcoin price: ${predicted_price:.2f}\n{recommendation}"


# %%

# %% 🎉 Example Prediction
message = predict_next_price(14, 0.2, 76721.68)
print("\n🧠 AI Prediction:", message)

# %% [markdown]
# #EARLIER

# %%
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report
# import xgboost as xgb

# # Features
# X = df[['predicted_sentiment']]
# y = df['price_up']

# # Stratified Train-test split (important for imbalanced data)
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, shuffle=True, stratify=y, test_size=0.2, random_state=42
# )

# # Compute scale_pos_weight for imbalance handling
# neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
# scale_pos_weight = neg / pos

# # Train model with imbalance parameter
# model = xgb.XGBClassifier(
#     use_label_encoder=False,
#     eval_metric='logloss',
#     scale_pos_weight=scale_pos_weight,
#     random_state=42
# )
# model.fit(X_train, y_train)

# # Predict and evaluate
# y_pred = model.predict(X_test)
# print(classification_report(y_test, y_pred, zero_division=0))


# %%
# print(df['price_up'].value_counts())


# %%
# from imblearn.over_sampling import SMOTE

# smote = SMOTE(random_state=42)
# X_resampled, y_resampled = smote.fit_resample(X, y)


# %%
# scale = len(y[y == 0]) / len(y[y == 1])  # = 2245 / 44

# model = xgb.XGBClassifier(scale_pos_weight=scale, eval_metric='logloss')


# %%
# print(df.columns)


# %%
# import xgboost as xgb
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# # ------------------- Data Preprocessing -------------------
# # Assuming df is your merged DataFrame
# df['hour'] = pd.to_datetime(df['created_at']).dt.hour
# df['day_of_week'] = pd.to_datetime(df['created_at']).dt.dayofweek

# df['price_previous_hour'] = df['price_usd'].shift(1)
# df['price_next_hour'] = df['price_usd'].shift(-1)  # Target
# df['sentiment'] = df['predicted_sentiment']

# df = df.dropna()  # Drop rows with NaN due to shifting

# # Features and target
# X = df[['sentiment', 'hour', 'price_previous_hour', 'day_of_week']]
# y = df['price_next_hour']

# # ------------------- Train/Test Split -------------------
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # ------------------- Train XGBoost Model -------------------
# model = xgb.XGBRegressor(objective='reg:squarederror', eval_metric='rmse')
# model.fit(X_train, y_train)

# # ------------------- Evaluation -------------------
# y_pred = model.predict(X_test)
# mae = mean_absolute_error(y_test, y_pred)
# rmse = np.sqrt(mean_squared_error(y_test, y_pred))
# print("Evaluation:")
# print("MAE:", mae)
# print("RMSE:", rmse)

# # ------------------- Plot Actual vs Predicted -------------------
# plt.figure(figsize=(10, 5))
# plt.plot(y_test.values[:100], label='Actual Price', marker='o')
# plt.plot(y_pred[:100], label='Predicted Price', marker='x')
# plt.title('Actual vs Predicted Bitcoin Prices (First 100 Test Samples)')
# plt.xlabel('Sample Index')
# plt.ylabel('Price in USD')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()

# # ------------------- Prediction Function -------------------
# def predict_next_price(hour, sentiment, previous_price):
#     input_data = pd.DataFrame([[sentiment, hour, previous_price, hour % 7]],
#                               columns=['sentiment', 'hour', 'price_previous_hour', 'day_of_week'])
#     predicted_price = model.predict(input_data)[0]

#     # Recommendation logic
#     if predicted_price > previous_price:
#         recommendation = "✅ Based on the prediction, it might be a good time to invest."
#     else:
#         recommendation = "❌ The predicted price is lower. You might want to wait before investing."

#     return f"💰 Predicted next hour Bitcoin price: ${predicted_price:.2f}\n{recommendation}"

# # ------------------- Example Prediction -------------------
# message = predict_next_price(14, 0.2, 76721.68)
# print(message)



