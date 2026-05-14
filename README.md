# Smart Product Pricing Prediction 🛍️📊

## Overview
This machine learning project predicts the price of products based on their catalog text descriptions and images. It demonstrates an end-to-end data science workflow, including data cleaning, feature engineering, natural language processing (NLP), model training, and evaluation.

## Features
- **Exploratory Data Analysis (EDA):** Analyzed price distributions and applied log-transformations to handle right-skewness common in pricing data.
- **Feature Engineering:** Extracted 11 meaningful numeric features from product descriptions (e.g., weight, pack size, volume, premium keywords) using regex.
- **Image Processing:** Extracted color histograms from product images using OpenCV to capture visual pricing signals.
- **Text Vectorization:** Used TF-IDF (Term Frequency-Inverse Document Frequency) with 5,000 features and bigrams to represent product descriptions.
- **Modeling:** Trained and compared multiple algorithms:
  - Ridge Regression
  - Random Forest Regressor
  - Gradient Boosting Regressor
- **Evaluation:** Utilized 5-fold cross-validation and visualized results using SMAPE, MAE, RMSE, and R² metrics.

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, OpenCV, Matplotlib, Seaborn, SciPy

## Results
- **Best Model:** Gradient Boosting Regressor
- **Validation SMAPE:** ~54.85%
- Achieved stable and consistent performance across 5-fold Cross-Validation.
- *Insight:* Log-transforming the target variable significantly improved the model's ability to handle outlier prices.

## Project Structure
- `SmartProductPricing_Clean.py` (or `.ipynb`): The main script containing the entire pipeline.
- `requirements.txt`: List of required Python dependencies.
- `test_out.csv`: Generated predictions on the test dataset.

## How to Run Locally
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Place `train.csv` and `test.csv` (from the dataset) in the project root directory.
4. Run the Jupyter Notebook or Python script to train the models and generate the prediction file.
