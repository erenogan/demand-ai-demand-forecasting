



# noinspection PyUnresolvedReferences
import pandas as pd
# noinspection PyUnresolvedReferences
import xgboost as xgb
# noinspection PyUnresolvedReferences
import pickle


from feature_engineering import df as engineered_df

print("🚀 STEP 1: INITIALIZING MODEL TRAINING PIPELINE 🚀\n")
print("✅ Feature engineering pipeline successfully connected!")
print(f"Total rows received for training: {len(engineered_df)}")

print("\n--- STEP 2: SEPARATING FEATURES AND TARGET (X & y) ---")


drop_columns = ['date', 'sales']

X_train = engineered_df.drop(columns=drop_columns)
y_train = engineered_df['sales']
print(f"✅ Training matrix is ready! Total feature count: {X_train.shape[1]}")
print(f"👉 Features that AI will learn from: {list(X_train.columns)}")

# Setting up the champion model with optimal hyperparameters to prevent overfitting
model = xgb.XGBRegressor(
    n_estimators=100,          # Number of decision trees to build sequentially
    max_depth=6,               # Maximum depth of a tree (Controls model complexity)
    learning_rate=0.1,         # Step size shrinkage used in update to prevent overfitting
    subsample=0.8,             # Subsample ratio of the training instances
    colsample_bytree=0.8,      # Subsample ratio of columns when constructing each tree
    random_state=42,           # Ensures reproducible results across runs
    n_jobs=-1                  # Use all available CPU cores for maximum speed
)

model.fit(X_train, y_train)

model_filename = 'depo_tahmin_modeli.pkl'
print(f"\n--- STEP 4: PACKAGING THE AI BRAIN TO '{model_filename}' ---")

# We open a file in 'wb' (write binary) mode and dump our trained model inside
with open(model_filename, 'wb') as file:
    pickle.dump(model, file)

print("\n🏆 CONGRATULATIONS EREN! The AI model is successfully born and saved to disk.")
print("👉 Check the left side-bar in PyCharm to confirm 'depo_tahmin_modeli.pkl' exists!")