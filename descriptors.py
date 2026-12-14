import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Read CSV file with SMILES strings
data = pd.read_csv("molecules.csv")

# Create a list to store the calculated descriptors
descriptors = []

# Process each SMILES string
for smiles in data['SMILES']:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            descriptor_values = []
            for descriptor in Descriptors.descList:
                try:
                    descriptor_value = descriptor[1](mol)
                    descriptor_values.append(descriptor_value)
                except:
                    descriptor_values.append(None)
            descriptors.append(descriptor_values)
        else:
            descriptors.append([None] * len(Descriptors.descList))
    except:
        descriptors.append([None] * len(Descriptors.descList))

# Create a DataFrame to store the results
results = pd.DataFrame(descriptors, columns=[descriptor[0] for descriptor in Descriptors.descList])

# Merge results with the original data
results = pd.concat([data, results], axis=1)

# Save results to a new CSV file
results.to_csv("prediction_dataset.csv", index=False)
