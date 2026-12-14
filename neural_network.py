import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import matplotlib as mpl

plt.rcParams['text.usetex'] = False  
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Times New Roman'  
mpl.rcParams['mathtext.it'] = 'Times New Roman:italic' 
mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'  

# Load the dataset
data = pd.read_csv("prediction_dataset.csv")

smiles_data = data["SMILES"]
data = data.drop(["SMILES"], axis=1)

# Impute the missing values with the mean
imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
data = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)

# Separate the features and target variable
X = data.drop("Normal Boiling Point (K)", axis=1)
y = data["Normal Boiling Point (K)"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_train_scaled = pd.DataFrame(X_train_scaled)
X_test_scaled = scaler.transform(X_test)
X_test_scaled = pd.DataFrame(X_test_scaled)

# minmaxscaler = MinMaxScaler()
# X_train_scaled = minmaxscaler.fit_transform(X_train)
# X_train_scaled = pd.DataFrame(X_train_scaled)
# X_test_scaled = minmaxscaler.transform(X_test)
# X_test_scaled = pd.DataFrame(X_test_scaled)

# Apply PCA with x components
pca = PCA(n_components=40)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# KMeans clustering, with rearrangement of clusters. Larger clusters give data to smaller clusters
optimal_k = 1
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
train_clusters = kmeans.fit_predict(X_train_pca)

# Determine the centroids of the clusters
centroids = kmeans.cluster_centers_

# Print the initial size of each cluster
print("Initial Cluster sizes (training):")
for cluster in range(optimal_k):
    size = np.sum(train_clusters == cluster)
    print(f"Cluster {cluster}: {size} samples")

# Post-processing to balance clusters relatively
def balance_clusters(X_pca, clusters, centroids, max_size_ratio=1.4):
    cluster_sizes = np.bincount(clusters)
    max_size = np.mean(cluster_sizes) * max_size_ratio

    for cluster in range(optimal_k):
        while cluster_sizes[cluster] > max_size:
            # Find the furthest point in this cluster
            cluster_points = np.where(clusters == cluster)[0]
            distances = np.linalg.norm(X_pca[cluster_points] - centroids[cluster], axis=1)
            furthest_point = cluster_points[np.argmax(distances)]
            
            # Find the nearest cluster with space
            distances_to_centroids = np.linalg.norm(X_pca[furthest_point] - centroids, axis=1)
            available_clusters = [i for i in range(optimal_k) if cluster_sizes[i] < max_size]
            
            if not available_clusters:
                print("No available clusters with space for balancing.")
                break

            nearest_cluster = min(available_clusters, key=lambda i: distances_to_centroids[i])
            
            # Reassign the point
            clusters[furthest_point] = nearest_cluster
            cluster_sizes[cluster] -= 1
            cluster_sizes[nearest_cluster] += 1

    return clusters

# Balance training clusters
balanced_train_clusters = balance_clusters(X_train_pca, train_clusters, centroids)

# Print the balanced size of each training cluster
print("\nBalanced Cluster sizes (training):")
for cluster in range(optimal_k):
    size = np.sum(balanced_train_clusters == cluster)
    print(f"Cluster {cluster}: {size} samples")

# Recompute centroids for balanced clusters
centroids = np.array([X_train_pca[balanced_train_clusters == i].mean(axis=0) for i in range(optimal_k)])

# Assign test data to the nearest centroid based on balanced training clusters
test_clusters = np.argmin(cdist(X_test_pca, centroids), axis=1)

# Print the initial size of each test cluster
print("\nInitial Cluster sizes (test):")
for cluster in range(optimal_k):
    size = np.sum(test_clusters == cluster)
    print(f"Cluster {cluster}: {size} samples")

# Post-processing to balance test clusters relatively
balanced_test_clusters = balance_clusters(X_test_pca, test_clusters, centroids)

# Print the balanced size of each test cluster
print("\nBalanced Cluster sizes (test):")
for cluster in range(optimal_k):
    size = np.sum(balanced_test_clusters == cluster)
    print(f"Cluster {cluster}: {size} samples")

# Initialize lists to store metrics and results
train_data = []
test_data = []
mse_list = []
mae_list = []
r2_list = []
train_mse_list = []
train_mae_list = []
train_r2_list = []

# Define a function to create and train the model
def create_model(input_shape):
    model = Sequential([
        Input(shape=(input_shape,)),
        Dense(10, activation="relu"),
        Dense(20, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
    return model

# Initialize arrays to store overall predictions
overall_train_pred_all = np.zeros_like(y_train, dtype=np.float64)
overall_test_pred_all = np.zeros_like(y_test, dtype=np.float64)

# Process each cluster
for cluster in range(optimal_k):
    # Get train and test data for the current cluster
    X_train_cluster = X_train_pca[balanced_train_clusters == cluster]
    y_train_cluster = y_train.iloc[balanced_train_clusters == cluster]
    X_test_cluster = X_test_pca[balanced_test_clusters == cluster]
    y_test_cluster = y_test.iloc[balanced_test_clusters == cluster]

    # Get SMILES notations for the current cluster
    smiles_train_cluster = smiles_data.iloc[X_train.index].iloc[np.where(balanced_train_clusters == cluster)[0]]
    smiles_test_cluster = smiles_data.iloc[X_test.index].iloc[np.where(balanced_test_clusters == cluster)[0]]

    # Print the size of the current cluster
    print(f"Size of Cluster {cluster + 1}: Train = {len(X_train_cluster)}, Test = {len(X_test_cluster)}")

    # Initialize lists to store cross-validation results
    cv_mse_list = []
    cv_mae_list = []
    cv_r2_list = []
    fold_models = []
    fold_epochs = []  # NEW: Track epochs per fold

    # Define KFold cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_index, val_index) in enumerate(kf.split(X_train_cluster)):
        X_train_fold, X_val_fold = X_train_cluster[train_index], X_train_cluster[val_index]
        y_train_fold, y_val_fold = y_train_cluster.iloc[train_index], y_train_cluster.iloc[val_index]

        # Create and train the model for the current fold
        model = create_model(input_shape=X_train_fold.shape[1])
        
        # UPDATED: Added min_delta
        early_stopping = EarlyStopping(
            monitor='val_loss', 
            patience=10, 
            min_delta=1.0,  
            restore_best_weights=True
        )
        
        history = model.fit(
            X_train_fold, y_train_fold, 
            epochs=800, 
            validation_data=(X_val_fold, y_val_fold), 
            callbacks=[early_stopping], 
            verbose=0
        )

        # NEW: Track epochs for this fold
        epochs_trained = len(history.history['loss'])
        best_epoch = np.argmin(history.history['val_loss']) + 1
        fold_epochs.append((epochs_trained, best_epoch))  # Store as tuple

        # Evaluate the model on the validation set
        val_y_pred = model.predict(X_val_fold)
        val_mse = mean_squared_error(y_val_fold, val_y_pred)
        val_mae = mean_absolute_error(y_val_fold, val_y_pred)
        val_r2 = r2_score(y_val_fold, val_y_pred)

        cv_mse_list.append(val_mse)
        cv_mae_list.append(val_mae)
        cv_r2_list.append(val_r2)
        fold_models.append(model)

    # Calculate average cross-validation metrics
    avg_cv_mse = np.mean(cv_mse_list)
    avg_cv_mae = np.mean(cv_mae_list)
    avg_cv_r2 = np.mean(cv_r2_list)

    print(f"Cluster {cluster + 1} Cross-Validation MSE: {avg_cv_mse}")
    print(f"Cluster {cluster + 1} Cross-Validation MAE: {avg_cv_mae}")
    print(f"Cluster {cluster + 1} Cross-Validation R2: {avg_cv_r2}")

    # Use the best fold's model (the one with the lowest validation MSE) for predictions
    best_fold_index = np.argmin(cv_mse_list)
    best_model = fold_models[best_fold_index]
    
    # NEW: Print info about the final model being used
    final_epochs_trained, final_best_epoch = fold_epochs[best_fold_index]
    print(f"Cluster {cluster + 1} Final Model (Fold {best_fold_index + 1}): Trained {final_epochs_trained} epochs, best at epoch {final_best_epoch}")
    print(f"Cluster {cluster + 1} Final Model Validation MSE: {cv_mse_list[best_fold_index]:.2f}")

    # Make predictions on the test set using the best fold's model
    test_y_pred = best_model.predict(X_test_cluster)
    train_y_pred = best_model.predict(X_train_cluster)

    # Calculate percent difference for test data
    test_percent_diff = 100 * np.abs(y_test_cluster.values - test_y_pred.flatten()) / ((y_test_cluster.values + test_y_pred.flatten()) / 2)
    train_percent_diff = 100 * np.abs(y_train_cluster.values - train_y_pred.flatten()) / ((y_train_cluster.values + train_y_pred.flatten()) / 2)

    # Collect data for Excel
    test_data.extend(zip(smiles_test_cluster, y_test_cluster, test_y_pred.flatten(), test_percent_diff, [cluster]*len(test_y_pred)))
    train_data.extend(zip(smiles_train_cluster, y_train_cluster, train_y_pred.flatten(), train_percent_diff, [cluster]*len(train_y_pred)))

    # Calculate metrics for the test data
    test_mse = mean_squared_error(y_test_cluster, test_y_pred)
    test_mae = mean_absolute_error(y_test_cluster, test_y_pred)
    test_r2 = r2_score(y_test_cluster, test_y_pred)

    mse_list.append(test_mse)
    mae_list.append(test_mae)
    r2_list.append(test_r2)

    # Calculate metrics for the train data
    train_mse = mean_squared_error(y_train_cluster, train_y_pred)
    train_mae = mean_absolute_error(y_train_cluster, train_y_pred)
    train_r2 = r2_score(y_train_cluster, train_y_pred)

    train_mse_list.append(train_mse)
    train_mae_list.append(train_mae)
    train_r2_list.append(train_r2)

    # Store predictions for overall plots
    overall_train_pred_all[balanced_train_clusters == cluster] = train_y_pred.flatten()
    overall_test_pred_all[balanced_test_clusters == cluster] = test_y_pred.flatten()


# Aggregate results for overall metrics
all_test_true = y_test.values
all_train_true = y_train.values

# Calculate overall metrics for testing data
overall_test_mse = mean_squared_error(all_test_true, overall_test_pred_all)
overall_test_mae = mean_absolute_error(all_test_true, overall_test_pred_all)
overall_test_r2 = r2_score(all_test_true, overall_test_pred_all)

# Calculate overall metrics for training data
overall_train_mse = mean_squared_error(all_train_true, overall_train_pred_all)
overall_train_mae = mean_absolute_error(all_train_true, overall_train_pred_all)
overall_train_r2 = r2_score(all_train_true, overall_train_pred_all)

# Print overall metrics for testing data
print(f'Overall Testing MSE: {overall_test_mse}')
print(f'Overall Testing MAE: {overall_test_mae}')
print(f'Overall Testing R2: {overall_test_r2}')

# Print overall metrics for training data
print(f'Overall Training MSE: {overall_train_mse}')
print(f'Overall Training MAE: {overall_train_mae}')
print(f'Overall Training R2: {overall_train_r2}')

# Display metrics for each cluster (test)
metrics_df = pd.DataFrame({
    'Cluster': range(1, optimal_k + 1),
    'MSE': mse_list,
    'MAE': mae_list,
    'R2': r2_list
})

print("Test metrics:")
print(metrics_df)

# Display metrics for each cluster (train)
train_metrics_df = pd.DataFrame({
    'Cluster': range(1, optimal_k + 1),
    'MSE': train_mse_list,
    'MAE': train_mae_list,
    'R2': train_r2_list
})

print("Train metrics:")
print(train_metrics_df)

# Create DataFrames for test data
test_df = pd.DataFrame(test_data, columns=['SMILES', 'Experimental', 'Predicted', 'Percent Difference', 'Cluster'])
train_df = pd.DataFrame(train_data, columns=['SMILES', 'Experimental', 'Predicted', 'Percent Difference', 'Cluster'])

# Save to Excel
with pd.ExcelWriter('neural_network_results.xlsx') as writer:
    test_df.to_excel(writer, sheet_name='Test Data', index=False)
    train_df.to_excel(writer, sheet_name='Train Data', index=False)

# Define function to plot overall results
def plot_overall_results(true_values, predicted_values, dataset_type, cluster_labels, r_squared):
    fig, ax = plt.subplots(figsize=(3.375, 3.375))
    palette = ['blue', 'red', 'purple', 'green']
    
    # Scatter plot with color-coded clusters
    sns.scatterplot(
        x=true_values, y=predicted_values, hue=cluster_labels, palette=palette,
        alpha=0.9, edgecolor='white', s=40, ax=ax)
    # Plot a y=x line for reference on the same Axes
    ax.plot([0, 800], [0, 800], color='red', linestyle='--', linewidth=2)
    ax.set_aspect('equal', adjustable='box')
    
    # X-axis label
    ax.set_xlabel(
        rf'$NBP_{{\mathrm{{exp}}}}^{{\mathrm{{{dataset_type}}}}}\ (\mathrm{{K}})$',
        fontsize=12,
        fontname='Times New Roman')

    # Y-axis label
    ax.set_ylabel(
        rf'$NBP_{{\mathrm{{pred}}}}^{{\mathrm{{{dataset_type}}}}}\ (\mathrm{{K}})$',
        fontsize=12,
        fontname='Times New Roman')
    ax.text(0.02, 0.98, f"R² = {r_squared:.2f}", transform=ax.transAxes,fontsize=12, fontname="Times New Roman", verticalalignment='top', horizontalalignment='left')
    # Customize legend
    handles, labels = ax.get_legend_handles_labels()
    custom_labels = ['1', '2', '3', '4']  # Custom cluster labels
    ax.legend(handles=handles[:len(custom_labels)], labels=custom_labels, 
              title='Cluster', title_fontsize='10', fontsize='8', loc='lower right', frameon=False)
    ticks = [0, 200, 400, 600, 800]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis='both', which='major', direction='in', labelsize=10)
    fig.subplots_adjust(bottom=0.13, top=0.99, left=0.23, right=0.96)
    fig.savefig(f"./{dataset_type}_plot_Overall.svg", format='svg', dpi=1200)
    plt.show()

import builtins

def cluster_plots(cluster_data, target_string):
    plt.rcParams['text.usetex'] = False  # Disable LaTeX rendering
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(8, 8), gridspec_kw={'hspace':0.003, 'wspace': 0.3})
    axes = axes.flatten()  # Flatten the array of axes
    subplot_letters = ['A', 'B', 'C', 'D']

    # Define the color palette
    color_palette = ['blue', 'red', 'purple', 'green']
    
    overall_min_actual = float(cluster_data['Experimental'].min())
    overall_max_actual = float(cluster_data['Experimental'].max())
    overall_min_predicted = float(cluster_data['Predicted'].min())
    overall_max_predicted = float(cluster_data['Predicted'].max())
    overall_min = builtins.min(overall_min_actual, overall_min_predicted)
    overall_max = builtins.max(overall_max_actual, overall_max_predicted)
    ticks = [0, 200, 400, 600, 800]
    
    for i, cluster in enumerate(cluster_data['Cluster'].unique()):
        ax = axes[i]  # Define the subplot axis
        cluster_group = cluster_data[cluster_data['Cluster'] == cluster]  # Filter the data for the cluster

        # Create scatter plot for each cluster
        sns.scatterplot(x='Experimental', y='Predicted', data=cluster_group, color=color_palette[i], ax=ax, edgecolor='white', s=80)

        min_extension_percentage = 0.1  # Define the range for the trendline extension (e.g., 10%)
        max_extension_percentage = 0.1
        data_range = overall_max - overall_min  # Calculate the range of the data
        trendline_start = overall_min - min_extension_percentage * data_range
        trendline_end = overall_max + max_extension_percentage * data_range

        ax.plot(
            [trendline_start, trendline_end],
            [trendline_start, trendline_end],
            color="red", linestyle="--", lw=2,
        )

        #ax.set_xlabel(f"η$_{{exp}}$({target_string})(mPa·s)", fontsize=14, fontname="Arial")
        #ax.set_ylabel(f"η$_{{pred}}$({target_string})(mPa·s)", fontsize=14, fontname="Arial")
        ax.set_xlabel(rf'$NBP_{{\mathrm{{exp}}}}^{{\mathrm{{{target_string}}}}}\ (\mathrm{{K}})$',
              fontsize=14, fontname='Times New Roman')
        ax.set_ylabel(rf'$NBP_{{\mathrm{{pred}}}}^{{\mathrm{{{target_string}}}}}\ (\mathrm{{K}})$',
              fontsize=14, fontname='Times New Roman')
        
        ax.text(0.05, 0.95, subplot_letters[i], transform=ax.transAxes, fontsize=20, verticalalignment='top')
        ax.grid(False)
        ax.tick_params(axis='both', which='both', direction='in', labelsize=9)

        ax.set_aspect('equal')
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlim(0,800)
        ax.set_ylim(0,800)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.07, top=0.99, left=0.12, right=0.98)

    plt.savefig(f"./{target_string}_plot.svg", format='svg', dpi=1200)
    plt.show()

# Plot the results for test data
plot_overall_results(all_test_true, overall_test_pred_all, "Testing", balanced_test_clusters, overall_test_r2)
cluster_plots(test_df, "Testing")

# Plot the results for train data
plot_overall_results(all_train_true, overall_train_pred_all, "Training", balanced_train_clusters, overall_train_r2)
cluster_plots(train_df, "Training")

######################################################################################################################

# Calculate residuals for training and test data
train_residuals = overall_train_pred_all - all_train_true
test_residuals = overall_test_pred_all - all_test_true

# Create DataFrames for plotting
train_residuals_df = pd.DataFrame({
    'Actual': all_train_true,
    'Residuals': train_residuals
})
test_residuals_df = pd.DataFrame({
    'Actual': all_test_true,
    'Residuals': test_residuals
})

# Function to create residuals plot
def plot_residuals(data, dataset_type, save_path):
    plt.figure(figsize=(6, 6))
    ax = sns.scatterplot(
        x='Actual', y='Residuals', data=data, color='purple', alpha=0.9, s=70
    )
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set_aspect('auto', adjustable='box')
    plt.xlabel(rf'$NBP_{{\mathrm{{ exp}}}}^{{\mathrm{{{dataset_type}}}}}\ (\mathrm{{K}})$',
               fontsize=18, fontname='Times New Roman')
    plt.ylabel('Residuals', fontsize=18, fontname='Times New Roman')
    plt.tick_params(axis='both', which='both', direction='in', labelsize=18)
    plt.subplots_adjust(bottom=0.13, top=0.95, left=0.18, right=0.95)
    plt.savefig(save_path, format='svg', dpi=1200)
    plt.show()

# Plot residuals for training data
plot_residuals(train_residuals_df, "Train", "Residuals_Train.svg")

# Plot residuals for test data
plot_residuals(test_residuals_df, "Test", "Residuals_Test.svg")

######################################################################################################################

# from sklearn.manifold import TSNE

# custom_palette =['red' , 'blue', 'green', 'purple']
# # Combine training and test data for t-SNE fitting
# combined_pca = np.vstack([X_train_pca, X_test_pca])
# combined_clusters = np.concatenate([balanced_train_clusters, balanced_test_clusters])

# # Perform t-SNE on combined PCA-transformed data
# tsne = TSNE(n_components=2, random_state=42)
# combined_tsne = tsne.fit_transform(combined_pca)

# # Split t-SNE results back into training and test subsets
# X_train_tsne = combined_tsne[:X_train_pca.shape[0]]
# X_test_tsne = combined_tsne[X_train_pca.shape[0]:]

# # Create DataFrames for plotting
# train_tsne_df = pd.DataFrame(data=X_train_tsne, columns=['TSNE Component 1', 'TSNE Component 2'])
# train_tsne_df['Cluster'] = balanced_train_clusters

# test_tsne_df = pd.DataFrame(data=X_test_tsne, columns=['TSNE Component 1', 'TSNE Component 2'])
# test_tsne_df['Cluster'] = balanced_test_clusters

# # Plot t-SNE for training data
# plt.figure(figsize=(3.375, 3.375))
# sns.scatterplot(x='TSNE Component 1', y='TSNE Component 2', hue='Cluster', data=test_tsne_df, palette=custom_palette, s=15, alpha=0.7)
# font_properties = {'fontsize': 12, 'fontname': 'Times New Roman'}
# plt.xlabel('TSNE Component 1', **font_properties)
# plt.ylabel('TSNE Component 2', **font_properties)
# plt.tick_params(axis='both', which='both', direction='in', labelsize=10)
# plt.xticks(fontsize=10, fontname='Times New Roman')
# plt.yticks(fontsize=10, fontname='Times New Roman')
# ax.set_aspect('equal', adjustable='box')
# # Customize legend
# ax = plt.gca()
# handles, labels = ax.get_legend_handles_labels()
# custom_labels = ['1', '2', '3', '4']  # Custom cluster labels
# ax.legend(handles=handles[:len(custom_labels)], labels=custom_labels, 
#           title='Cluster', title_fontsize='10', fontsize='8', loc='lower right', frameon=True)
# plt.subplots_adjust(left=0.2, right=.99, top=.99,bottom=0.13)
# plt.savefig('Train_tSNE.svg', format='svg', dpi=1200)
# plt.show()

#############################################################################################################

# To save model

# Define the path where the model will be saved
best_model_save_path = "./best_model.h5"

# Save the best model
best_model.save(best_model_save_path)
print(f"The best model has been saved to {best_model_save_path}.")

# To reload model

# from tensorflow.keras.models import load_model

# # Load the saved model
# loaded_model = load_model("./best_model.h5")

# # Use the model for predictions or further training
# predictions = loaded_model.predict(X_test_cluster)