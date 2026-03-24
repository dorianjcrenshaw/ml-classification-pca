# Machine Learning Classification with PCA

This project compares the performance of a decision tree classifier before and after applying Principal Component Analysis (PCA) to the dataset.

## Dataset
The project uses the Breast Cancer Wisconsin dataset from scikit-learn.

## What the Project Does
- Loads and prepares the dataset
- Standardizes the feature values
- Trains a decision tree classifier on the original data
- Applies PCA for dimensionality reduction
- Trains a second decision tree classifier on the transformed data
- Compares model accuracy before and after PCA

## Purpose
The purpose of this project is to show how dimensionality reduction can affect machine learning model performance and help simplify complex datasets.

## How to Run
1. Clone the repository
2. Install dependencies:
   pip install -r requirements.txt
3. Run the program:
   python ml_classification_pca.py

## Output
The program prints:
- Accuracy without PCA
- Accuracy with PCA
- Explained variance ratio for the selected principal components
