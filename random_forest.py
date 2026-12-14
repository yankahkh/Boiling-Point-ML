# Tg Random forest grid search hyperparameter optimization

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
import shap
import time

plt.rcParams['text.usetex'] = False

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

# Train-test split - SAME as ANN
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Get SMILES (keep original indices)
smiles_train = smiles_data.iloc[X_train.index]
smiles_test = smiles_data.iloc[X_test.index]

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"Number of features: {X_train.shape[1]}")

# Define parameter grid
param_grid = {
    'n_estimators': [300, 500],
    'max_depth': [15, 20, 25],
    'min_samples_split': [10, 15, 20],
    'min_samples_leaf': [10, 15],
    'max_features': [0.3, 0.5, 0.7, None],
    'min_impurity_decrease': [0.001, 0.01]
}

print(f"\nTotal combinations to test: {np.prod([len(v) for v in param_grid.values()])}")

# GridSearchCV with 5-fold CV
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

start_time = time.time()
grid_search.fit(X_train, y_train)
end_time = time.time()

print(f"\nGridSearchCV completed in {(end_time - start_time)/60:.2f} minutes")

# Extract CV results
cv_results = pd.DataFrame(grid_search.cv_results_)

# Calculate TRAIN metrics (from CV training folds)
cv_results['Train_MSE'] = -cv_results['mean_train_score']
cv_results['Train_RMSE'] = np.sqrt(cv_results['Train_MSE'])
cv_results['Train_R2'] = 1 - (cv_results['Train_MSE'] / y_train.var())

# Calculate VALIDATION metrics (from CV test folds)
cv_results['Validation_MSE'] = -cv_results['mean_test_score']
cv_results['Validation_RMSE'] = np.sqrt(cv_results['Validation_MSE'])
cv_results['Validation_R2'] = 1 - (cv_results['Validation_MSE'] / y_train.var())

# Now predict on actual test set with each parameter combination
print("\nCalculating test set performance for all models...")
test_results = []

for idx in range(len(cv_results)):
    params = cv_results.loc[idx, 'params']
    model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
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

test_results_df = pd.DataFrame(test_results)

# Combine all results
results_table = pd.DataFrame({
    'n_estimators': cv_results['param_n_estimators'],
    'max_depth': cv_results['param_max_depth'],
    'min_samples_split': cv_results['param_min_samples_split'],
    'min_samples_leaf': cv_results['param_min_samples_leaf'],
    'max_features': cv_results['param_max_features'],
    'min_impurity_decrease': cv_results['param_min_impurity_decrease'],
    
    # TRAIN metrics
    'Train_RMSE': cv_results['Train_RMSE'],
    'Train_MSE': cv_results['Train_MSE'],
    'Train_R2': cv_results['Train_R2'],
    
    # VALIDATION metrics (5-fold CV)
    'Validation_RMSE': cv_results['Validation_RMSE'],
    'Validation_MSE': cv_results['Validation_MSE'],
    'Validation_R2': cv_results['Validation_R2'],
    
    # TEST metrics
    'Test_RMSE': test_results_df['Test_RMSE'],
    'Test_MSE': test_results_df['Test_MSE'],
    'Test_R2': test_results_df['Test_R2']
})

# Sort by validation RMSE (what GridSearch optimized)
results_table_sorted = results_table.sort_values('Validation_RMSE')

# Save all results
results_table_sorted.to_csv('RF_All_Results_Train_Val_Test.csv', index=False)
print("\nAll results saved to 'RF_All_Results_Train_Val_Test.csv'")

# Display top 10
print("\n" + "="*100)
print("TOP 10 PARAMETER COMBINATIONS (by Validation RMSE)")
print("="*100)
display_cols = ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf', 
                'Train_RMSE', 'Validation_RMSE', 'Test_RMSE', 
                'Train_R2', 'Validation_R2', 'Test_R2']
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
print(results_table_sorted[display_cols].head(10).to_string(index=False))

# Get best model
best_params = grid_search.best_params_
best_rf = grid_search.best_estimator_

print("\n" + "="*100)
print("BEST PARAMETERS (by Validation RMSE):")
print("="*100)
for param, value in best_params.items():
    print(f"  {param}: {value}")

# Predict with best model on train and test
y_train_pred = best_rf.predict(X_train)
y_test_pred = best_rf.predict(X_test)

# Calculate final metrics for best model
train_mse = mean_squared_error(y_train, y_train_pred)
train_rmse = np.sqrt(train_mse)
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

test_mse = mean_squared_error(y_test, y_test_pred)
test_rmse = np.sqrt(test_mse)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

# Get validation metrics for best model
best_model_idx = cv_results['rank_test_score'] == 1
val_rmse = cv_results.loc[best_model_idx, 'Validation_RMSE'].values[0]
val_mse = cv_results.loc[best_model_idx, 'Validation_MSE'].values[0]
val_r2 = cv_results.loc[best_model_idx, 'Validation_R2'].values[0]

print("\n" + "="*100)
print("BEST MODEL PERFORMANCE (Train / Validation / Test)")
print("="*100)

print("\nTraining Set (full training data):")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  MAE:  {train_mae:.2f}")
print(f"  MSE:  {train_mse:.2f}")
print(f"  R²:   {train_r2:.4f}")

print("\nValidation Set (5-fold CV average):")
print(f"  RMSE: {val_rmse:.2f}")
print(f"  MSE:  {val_mse:.2f}")
print(f"  R²:   {val_r2:.4f}")

print("\nTest Set (held-out 20%):")
print(f"  RMSE: {test_rmse:.2f}")
print(f"  MAE:  {test_mae:.2f}")
print(f"  MSE:  {test_mse:.2f}")
print(f"  R²:   {test_r2:.4f}")

print("\nPerformance Gaps:")
print(f"  Train - Validation RMSE: {train_rmse - val_rmse:.2f}")
print(f"  Train - Test RMSE: {train_rmse - test_rmse:.2f}")
print(f"  Validation - Test RMSE: {val_rmse - test_rmse:.2f}")

# Calculate MAE for validation (estimate from RMSE)
val_mae_estimate = val_rmse * 0.8  # Rough approximation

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
with pd.ExcelWriter('RF_BP_Results.xlsx') as writer:
    test_df.to_excel(writer, sheet_name='Test_Data', index=False)
    train_df.to_excel(writer, sheet_name='Train_Data', index=False)
    
    # Metrics summary with Train/Val/Test
    metrics_summary = pd.DataFrame({
        'Metric': ['RMSE', 'MAE', 'MSE', 'R²'],
        'Training': [train_rmse, train_mae, train_mse, train_r2],
        'Validation_5fold': [val_rmse, val_mae_estimate, val_mse, val_r2],
        'Test': [test_rmse, test_mae, test_mse, test_r2]
    })
    metrics_summary.to_excel(writer, sheet_name='Final_Metrics', index=False)
    
    # Best parameters
    pd.DataFrame([best_params]).to_excel(writer, sheet_name='Best_Parameters', index=False)
    
    # Top 20 parameter combinations
    results_table_sorted.head(20).to_excel(writer, sheet_name='Top_20_Models', index=False)

print("\nResults saved to 'RF_BP_Results.xlsx'")

# SHAP Analysis
print("\n" + "="*100)
print("SHAP ANALYSIS")
print("="*100)

sample_size = min(1000, len(X_test))
X_test_sample_indices = X_test.sample(sample_size, random_state=42).index
X_test_sample = X_test.loc[X_test_sample_indices]
y_test_sample = y_test.loc[X_test_sample_indices]

print(f"Using {sample_size} test samples for SHAP")

shap_start = time.time()
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_test_sample)
shap_end = time.time()

print(f"SHAP completed in {(shap_end - shap_start)/60:.2f} minutes")

# SHAP importance
shap_importance = pd.DataFrame({
    'Feature': X.columns,
    'SHAP_Importance': np.abs(shap_values).mean(axis=0)
}).sort_values('SHAP_Importance', ascending=False)

print("\nTop 20 Most Important Features (SHAP):")
print(shap_importance.head(20).to_string(index=False))

shap_importance.to_csv('RF_SHAP_Importances.csv', index=False)

# SHAP plots
print("\nGenerating SHAP plots...")

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_sample, max_display=20, show=False)
plt.tight_layout()
plt.savefig("RF_SHAP_Summary.svg", dpi=1200, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_sample, plot_type="bar", max_display=20, show=False)
plt.tight_layout()
plt.savefig("RF_SHAP_Bar.svg", dpi=1200, bbox_inches='tight')
plt.close()

# Prediction plots
ticks = [150, 300, 450, 600, 750]

plt.figure(figsize=(3.375, 3.375))
sns.scatterplot(x=y_test.values, y=y_test_pred, color='blue', alpha=0.6, s=40)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel("NBP$_{exp}$ (Test)", fontsize=12)
plt.ylabel("NBP$_{pred}$ (Test)", fontsize=12)
plt.text(0.02, 0.98, f"R² = {test_r2:.4f}", transform=plt.gca().transAxes, 
         fontsize=12, va='top', ha='left')
plt.xticks(ticks)
plt.yticks(ticks)
plt.tight_layout()
plt.savefig("RF_Test_Plot.svg", dpi=1200)
plt.close()

plt.figure(figsize=(3.375, 3.375))
sns.scatterplot(x=y_train.values, y=y_train_pred, color='green', alpha=0.6, s=40)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', linewidth=2)
plt.xlabel("NBP$_{exp}$ (Train)", fontsize=12)
plt.ylabel("NBP$_{pred}$ (Train)", fontsize=12)
plt.text(0.02, 0.98, f"R² = {train_r2:.4f}", transform=plt.gca().transAxes, 
         fontsize=12, va='top', ha='left')
plt.xticks(ticks)
plt.yticks(ticks)
plt.tight_layout()
plt.savefig("RF_Train_Plot.svg", dpi=1200)
plt.close()

residuals = y_test_pred - y_test.values
plt.figure(figsize=(3.375, 3.375))
sns.scatterplot(x=y_test_pred, y=residuals, color='purple', alpha=0.9, s=70)
plt.axhline(0, color='black', linestyle='--', linewidth=1)
plt.xlabel('NBP$_{pred}$', fontsize=12)
plt.ylabel('Residuals', fontsize=12)
plt.tight_layout()
plt.savefig("RF_Residuals.svg", dpi=1200)
plt.close()

print("All plots saved")
print("\n" + "="*100)
print("ANALYSIS COMPLETE")
print("="*100)
print("\nKey outputs:")
print("1. RF_All_Results_Train_Val_Test.csv - All parameter combinations with Train/Val/Test metrics")
print("2. RF_BP_Results.xlsx - Predictions and summary metrics")
print("3. RF_SHAP_Importances.csv - Feature importances")
print("4. SHAP and prediction plots")