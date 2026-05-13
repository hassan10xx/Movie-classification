# MovieInsight ML
A comprehensive machine learning project that tackles two predictive tasks on 
movie data: **genre classification** and **box-office revenue prediction**. 
Built as part of a machine learning course, this project covers the full ML 
pipeline from raw data to model evaluation.

## Dataset
The train/test CSV files can be downloaded from [this Google Drive folder](https://drive.google.com/drive/folders/1-2u3LzkEjEw4uUIESJbRKUolSHE_BtAc?usp=drive_link).

## Overview
Given a movie's metadata (budget, popularity, runtime, votes) and textual 
overview, the project trains and benchmarks multiple ML models to:
1. **Classify** the primary genre of a movie (multi-class classification)
2. **Predict** the box-office revenue of a movie (regression)

## Pipeline
### Data Preparation & EDA
- Loads train/test splits from CSV
- Filters out movies with zero budget or revenue
- Analyzes missing values, distributions (PMF), and genre frequencies
- Visualizes key numeric features: revenue, budget, popularity, runtime, vote average, vote count

### Feature Engineering
- Extracts primary genre from multi-genre strings
- Computes **word count** and **average word length** from movie overviews
- Performs **sentiment analysis** using VADER (`vaderSentiment`) on overview text

### Vectorization & Normalization
- **TF-IDF** vectorization on movie overviews (5000 features, unigrams, English stopwords removed)
- **Truncated SVD** (50 components) for dimensionality reduction of TF-IDF matrix
- **StandardScaler** normalization on numeric features
- Final feature matrix = concatenation of SVD-reduced text features + scaled numeric features

### Classification Models (Genre Prediction)
All models trained on the same feature matrix and evaluated with accuracy, precision, recall, F1-score, and confusion matrix:
- Decision Tree
- Random Forest
- Logistic Regression (Multinomial)
- K-Nearest Neighbors (KNN)
- XGBoost
- LightGBM
- CatBoost
- AdaBoost

### Regression Models (Revenue Prediction)
Separate preprocessing using only numeric features (budget, popularity, runtime, vote average, vote count). Target variable (revenue) is standardized. Models evaluated with RMSE, MAE, and R²:
- Decision Tree Regressor
- Random Forest Regressor
- Linear Regression
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor
- AdaBoost Regressor

## Tech Stack
- **Language:** Python
- **Data:** Pandas, NumPy
- **ML:** Scikit-learn, XGBoost, LightGBM, CatBoost
- **NLP:** TF-IDF, TruncatedSVD, VADER Sentiment
- **Visualization:** Matplotlib
