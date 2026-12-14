# Predicting normal boiling points from molecular structure

How much can molecular connectivity and polarity tell us about boiling point? This project converts SMILES strings to RDKit descriptors and compares CatBoost, random forest and a TensorFlow neural network. The random forest script uses SHAP to examine which descriptors influence predictions.

## Original study

The study used 5,083 compounds, with 4,066 training examples and 1,017 test examples. The project presentation reports test R² values of 0.94 for CatBoost, 0.92 for random forest and 0.86 for the neural network. These historical results have not been regenerated with this portfolio copy. The original scripts impute missing values before splitting. For a stricter benchmark, fit all preprocessing within each training fold and reserve an untouched test set.

## Run locally

Use a Python 3.11 virtual environment. Run the following commands from the repository root.

    python -m pip install -r requirements.txt
    python descriptors.py

The six illustrative rows in molecules.csv are for checking descriptor generation only. The full study data are excluded. To train models, first replace molecules.csv with a sufficiently large dataset containing only SMILES and Normal Boiling Point (K). Check for invalid structures, duplicates and missing targets. Run descriptors.py again to produce prediction_dataset.csv, then select a model.

    python catboost_search.py
    python random_forest.py
    python neural_network.py

Grid searches can take substantial time. The model scripts generate plots and results files in the working directory. Descriptor availability depends on RDKit version. This public version uses one shared descriptor input in place of local machine paths and separately prepared files.
