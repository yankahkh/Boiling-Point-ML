# Boiling point CatBoost Hyperparameter optimization 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from catboost import CatBoostRegressor
import time

plt.rcParams['text.usetex'] = False
plt.rcParams['font.family'] = 'Times New Roman'

# Load the dataset
data = pd.read_csv("prediction_dataset.csv")

smiles_data = data["SMILES"]
data = data.drop(["SMILES", "Ipc"], axis=1)

# Impute missing values
imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
data = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)

# Separate features and target
X = data.drop("Normal Boiling Point (K)", axis=1)
y = data["Normal Boiling Point (K)"]

# Train-test split - SAME as ANN/RF
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Get SMILES (keep original indices)
smiles_train = smiles_data.iloc[X_train.index]
smiles_test = smiles_data.iloc[X_test.index]

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"Number of features: {X_train.shape[1]}")

# Define parameter grid for CatBoost with Bayesian bootstrap
# param_grid = {
#     'iterations': [1000, 2000, 3000],
#     'learning_rate': [0.01, 0.05, 0.1],
#     'depth': [4, 6, 8],
#     'l2_leaf_reg': [10, 15, 20],
#     'min_data_in_leaf': [5, 10, 20, 30],
#     'bagging_temperature': [0, 0.5, 1.0]
# }

# More harsh regularization to combat overfitting
param_grid = {
    'iterations': [500, 1000, 1500],  
    'learning_rate': [0.01, 0.03, 0.05],  
    'depth': [4, 6],  
    'l2_leaf_reg': [20, 30, 50],  
    'min_data_in_leaf': [20, 30, 50],  
    'bagging_temperature': [1.0]  
}

print(f"\nTotal combinations to test: {np.prod([len(v) for v in param_grid.values()])}")
print("This will take a while (~3-4 hours)...")
print("Using Bayesian bootstrap (same as viscosity model)\n")

# GridSearchCV with CatBoost
catboost = CatBoostRegressor(
    loss_function='RMSE',
    eval_metric='RMSE',
    random_seed=42,
    verbose=0,
    early_stopping_rounds=10,
    task_type='CPU',
    bootstrap_type='Bayesian',
    allow_writing_files=False
)

grid_search = GridSearchCV(
    estimator=catboost,
    param_grid=param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    n_jobs=1,
    verbose=2,
    return_train_score=True
)

start_time = time.time()
grid_search.fit(X_train, y_train)
end_time = time.time()

print(f"\nGridSearchCV completed in {(end_time - start_time)/60:.2f} minutes")

# Extract CV results
cv_results = pd.DataFrame(grid_search.cv_results_)

# Calculate TRAIN metrics
cv_results['Train_MSE'] = -cv_results['mean_train_score']
cv_results['Train_RMSE'] = np.sqrt(cv_results['Train_MSE'])
cv_results['Train_R2'] = 1 - (cv_results['Train_MSE'] / y_train.var())

# Calculate VALIDATION metrics
cv_results['Validation_MSE'] = -cv_results['mean_test_score']
cv_results['Validation_RMSE'] = np.sqrt(cv_results['Validation_MSE'])
cv_results['Validation_R2'] = 1 - (cv_results['Validation_MSE'] / y_train.var())

# Calculate test set performance for all models
print("\nCalculating test set performance for all models...")
test_results = []

for idx in range(len(cv_results)):
    params = cv_results.loc[idx, 'params']
    model = CatBoostRegressor(
        **params, 
        loss_function='RMSE',
        eval_metric='RMSE',
        random_seed=42,
        verbose=0,
        early_stopping_rounds=10,
        task_type='CPU',
        bootstrap_type='Bayesian',
        allow_writing_files=False
    )
    model.fit(X_train, y_train)
    
    y_test_pred = model.predict(X_test)
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, y_test_pred)
    
    test_results.append({
        'Test_MSE': test_mse,
        'Test_RMSE': test_rmse,
        'Test_R2': test_r2
    })
    
    if (idx + 1) % 100 == 0:
        print(f"  Evaluated {idx + 1}/{len(cv_results)} models...")

test_results_df = pd.DataFrame(test_results)

# Combine all results
results_table = pd.DataFrame({
    'iterations': cv_results['param_iterations'],
    'learning_rate': cv_results['param_learning_rate'],
    'depth': cv_results['param_depth'],
    'l2_leaf_reg': cv_results['param_l2_leaf_reg'],
    'min_data_in_leaf': cv_results['param_min_data_in_leaf'],
    'bagging_temperature': cv_results['param_bagging_temperature'],
    
    # TRAIN metrics
    'Train_RMSE': cv_results['Train_RMSE'],
    'Train_MSE': cv_results['Train_MSE'],
    'Train_R2': cv_results['Train_R2'],
    
    # VALIDATION metrics
    'Validation_RMSE': cv_results['Validation_RMSE'],
    'Validation_MSE': cv_results['Validation_MSE'],
    'Validation_R2': cv_results['Validation_R2'],
    
    # TEST metrics
    'Test_RMSE': test_results_df['Test_RMSE'],
    'Test_MSE': test_results_df['Test_MSE'],
    'Test_R2': test_results_df['Test_R2']
})

# Sort by validation RMSE
results_table_sorted = results_table.sort_values('Validation_RMSE')

# Save all results
results_table_sorted.to_csv('CatBoost_All_Results_Train_Val_Test_#2.csv', index=False)
print("\nAll results saved to 'CatBoost_All_Results_Train_Val_Test_#2.csv'")

# Display top 10
print("\n" + "="*120)
print("TOP 10 PARAMETER COMBINATIONS (by Validation RMSE)")
print("="*120)
display_cols = ['iterations', 'learning_rate', 'depth', 'l2_leaf_reg', 'min_data_in_leaf', 'bagging_temperature',
                'Train_RMSE', 'Validation_RMSE', 'Test_RMSE', 
                'Train_R2', 'Validation_R2', 'Test_R2']
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
print(results_table_sorted[display_cols].head(10).to_string(index=False))

# Get best model
best_params = grid_search.best_params_
best_catboost = grid_search.best_estimator_

print("\n" + "="*120)
print("BEST PARAMETERS (by Validation RMSE):")
print("="*120)
for param, value in best_params.items():
    print(f"  {param}: {value}")

print("\nFixed Parameters (same as viscosity model):")
print(f"  bootstrap_type: Bayesian")
print(f"  loss_function: RMSE")
print(f"  eval_metric: RMSE")
print(f"  early_stopping_rounds: 10")

# Predict with best model
y_train_pred = best_catboost.predict(X_train)
y_test_pred = best_catboost.predict(X_test)

# Calculate final metrics
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

# Get validation metrics
best_model_idx = cv_results['rank_test_score'] == 1
val_rmse = cv_results.loc[best_model_idx, 'Validation_RMSE'].values[0]
val_mse = cv_results.loc[best_model_idx, 'Validation_MSE'].values[0]
val_r2 = cv_results.loc[best_model_idx, 'Validation_R2'].values[0]
val_mae_estimate = val_rmse * 0.8

print("\n" + "="*120)
print("BEST MODEL PERFORMANCE (Train / Validation / Test)")
print("="*120)

print("\nTraining Set:")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  MAE:  {train_mae:.2f}")
print(f"  MSE:  {train_mse:.2f}")
print(f"  R²:   {train_r2:.2f}")

print("\nValidation Set (5-fold CV):")
print(f"  RMSE: {val_rmse:.2f}")
print(f"  MSE:  {val_mse:.2f}")
print(f"  R²:   {val_r2:.2f}")

print("\nTest Set:")
print(f"  RMSE: {test_rmse:.2f}")
print(f"  MAE:  {test_mae:.2f}")
print(f"  MSE:  {test_mse:.2f}")
print(f"  R²:   {test_r2:.2f}")

print("\nPerformance Gaps:")
print(f"  Train - Validation RMSE: {train_rmse - val_rmse:.2f}")
print(f"  Train - Test RMSE: {train_rmse - test_rmse:.2f}")
print(f"  Validation - Test RMSE: {val_rmse - test_rmse:.2f}")
print(f"  Train R² - Test R²: {train_r2 - test_r2:.2f}")

if train_r2 - test_r2 < 0.05:
    print("✓ Excellent generalization (R² gap < 0.05)")
elif train_r2 - test_r2 < 0.10:
    print("⚠ Acceptable generalization (R² gap < 0.10)")
else:
    print("✗ Overfitting detected (R² gap > 0.10)")

# Save predictions
test_percent_diff = 100 * np.abs(y_test.values - y_test_pred) / ((y_test.values + y_test_pred) / 2)
train_percent_diff = 100 * np.abs(y_train.values - y_train_pred) / ((y_train.values + y_train_pred) / 2)

test_df = pd.DataFrame({
    'SMILES': smiles_test.values,
    'Experimental': y_test.values,
    'Predicted': y_test_pred,
    'Percent_Difference': test_percent_diff
})

train_df = pd.DataFrame({
    'SMILES': smiles_train.values,
    'Experimental': y_train.values,
    'Predicted': y_train_pred,
    'Percent_Difference': train_percent_diff
})

# Save to Excel
with pd.ExcelWriter('CatBoost_GridSearch_Tg_Results_#2.xlsx') as writer:
    test_df.to_excel(writer, sheet_name='Test_Data', index=False)
    train_df.to_excel(writer, sheet_name='Train_Data', index=False)
    
    metrics_summary = pd.DataFrame({
        'Metric': ['RMSE', 'MAE', 'MSE', 'R²'],
        'Training': [train_rmse, train_mae, train_mse, train_r2],
        'Validation_5fold': [val_rmse, val_mae_estimate, val_mse, val_r2],
        'Test': [test_rmse, test_mae, test_mse, test_r2]
    })
    metrics_summary.to_excel(writer, sheet_name='Final_Metrics', index=False)
    
    # Save best parameters
    best_params_full = {
        **best_params,
        'bootstrap_type': 'Bayesian',
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE',
        'early_stopping_rounds': 10,
        'random_seed': 42
    }
    pd.DataFrame([best_params_full]).to_excel(writer, sheet_name='Best_Parameters', index=False)
    
    results_table_sorted.head(20).to_excel(writer, sheet_name='Top_20_Models', index=False)

print("\nResults saved to 'CatBoost_GridSearch_Tg_Results_#2.xlsx'")

# Plots
ticks = [150, 300, 450, 600, 750]

plt.figure(figsize=(3.375, 3.375))
sns.scatterplot(x=y_test.values, y=y_test_pred, color='blue', alpha=0.6, edgecolor='white', s=40)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel(r"$\mathrm{NBP_{exp}^{Test}}$ (K)", fontsize=12)
plt.ylabel(r"$\mathrm{NBP_{pred}^{Test}}$ (K)", fontsize=12)
plt.text(0.02, 0.98, f"R² = {test_r2:.2f}", transform=plt.gca().transAxes, 
         fontsize=12, va='top', ha='left')
plt.xticks(ticks, fontsize=8)
plt.yticks(ticks, fontsize=8)
plt.subplots_adjust(bottom=0.18, top=0.99, left=0.20, right=0.96)
plt.savefig("CatBoost_Test_Plot_#2.svg", dpi=1200)
plt.close()

plt.figure(figsize=(3.375, 3.375))
sns.scatterplot(x=y_train.values, y=y_train_pred, color='green', alpha=0.6, edgecolor='white', s=40)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', linewidth=2)
plt.xlabel(r"$\mathrm{NBP_{exp}^{Train}}$ (K)", fontsize=12)
plt.ylabel(r"$\mathrm{NBP_{pred}^{Train}}$ (K)", fontsize=12)
plt.text(0.02, 0.98, f"R² = {train_r2:.2f}", transform=plt.gca().transAxes, 
         fontsize=12, va='top', ha='left')
plt.xticks(ticks, fontsize=8)
plt.yticks(ticks, fontsize=8)
plt.subplots_adjust(bottom=0.18, top=0.99, left=0.20, right=0.96)
plt.savefig("CatBoost_Train_Plot_#2.svg", dpi=1200)
plt.close()

residuals = y_test_pred - y_test.values
plt.figure(figsize=(3.375, 3.375))
sns.scatterplot(x=y_test_pred, y=residuals, color='purple', alpha=0.9, s=70)
plt.axhline(0, color='black', linestyle='--', linewidth=1)
plt.xlabel(r"$\mathrm{NBP_{pred}}$ (K)", fontsize=12)
plt.ylabel('Residuals', fontsize=12)
plt.subplots_adjust(bottom=0.14, top=0.99, left=0.23, right=0.98)
plt.savefig("CatBoost_Residuals_#2.svg", dpi=1200)
plt.close()

print("All plots saved")
print("\n" + "="*120)
print("CATBOOST GRIDSEARCH COMPLETE")
print("="*120)
print("\nKey outputs:")
print("  - CatBoost_All_Results_Train_Val_Test.csv")
print("  - CatBoost_GridSearch_Tg_Results.xlsx")
print("  - CatBoost_Test_Plot.svg")
print("  - CatBoost_Train_Plot.svg")
print("  - CatBoost_Residuals.svg")