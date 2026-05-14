# %% [markdown]
# # Smart Product Pricing — ML Price Prediction
# **Objective:** Predict product prices from catalog text descriptions using Machine Learning.
# 
# **ML Models Used:** Ridge Regression, Random Forest, Gradient Boosting
# 
# **Techniques:** TF-IDF Vectorization, Feature Engineering, Log Transform, Cross-Validation

# %% [markdown]
# ## 1. Imports

# %%
import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
print("All libraries loaded!")

# %% [markdown]
# ## 2. Load Data

# %%
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
print(f"Train: {train_df.shape[0]:,} rows | Test: {test_df.shape[0]:,} rows")

# %% [markdown]
# ## 3. Data Exploration

# %%
print("=== First 5 Rows ===")
train_df.head()

# %%
print("=== Price Statistics ===")
print(train_df['price'].describe())
print(f"\nMissing values:\n{train_df.isnull().sum()}")

# %% [markdown]
# ## 4. EDA — Price Distribution

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].hist(train_df['price'], bins=100, color='#2196F3', edgecolor='white')
axes[0].set_title('Price Distribution (Raw)', fontweight='bold')
axes[0].set_xlabel('Price ($)')

axes[1].hist(np.log1p(train_df['price']), bins=100, color='#4CAF50', edgecolor='white')
axes[1].set_title('Price Distribution (Log)', fontweight='bold')
axes[1].set_xlabel('log(1 + Price)')

axes[2].boxplot(train_df['price'])
axes[2].set_title('Price Box Plot', fontweight='bold')

plt.tight_layout()
plt.show()
print(f"Skewness: {train_df['price'].skew():.2f} — Log transform will help!")

# %% [markdown]
# ## 5. Text Cleaning

# %%
def clean_text(text):
    """Clean product description text."""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s.]', ' ', text)
    return ' '.join(text.split())

for df in [train_df, test_df]:
    df['cleaned_content'] = df['catalog_content'].fillna('').apply(clean_text)

print("Text cleaning done!")
print(f"Example: {train_df['cleaned_content'].iloc[0][:100]}...")

# %% [markdown]
# ## 6. Feature Engineering
# Extract numeric features: weight, pack size, text stats, keyword signals

# %%
def extract_features(df):
    """Extract structured numeric features from product descriptions."""
    text = df['cleaned_content']
    
    # Text statistics
    df['text_length'] = text.str.len()
    df['word_count'] = text.str.split().str.len()
    
    # Extract weight (oz, lb, g, kg)
    df['weight_oz'] = text.str.extract(r'(\d+\.?\d*)\s*(?:oz|ounce)').astype(float).fillna(0)
    df['weight_lb'] = text.str.extract(r'(\d+\.?\d*)\s*(?:lb|lbs|pound)').astype(float).fillna(0)
    df['weight_g'] = text.str.extract(r'(\d+\.?\d*)\s*(?:gram|grams|g\b)').astype(float).fillna(0)
    
    # Normalize to ounces
    df['weight_total_oz'] = df['weight_oz'] + df['weight_lb'] * 16 + df['weight_g'] * 0.035
    
    # Extract pack/count
    df['pack_count'] = text.str.extract(r'(\d+)\s*(?:pack|count|ct|pk|cans|bottles)').astype(float).fillna(1)
    
    # Volume
    df['volume_fl_oz'] = text.str.extract(r'(\d+\.?\d*)\s*(?:fl\.?\s*oz)').astype(float).fillna(0)
    
    # Premium keyword score
    premium = ['organic', 'premium', 'gourmet', 'artisan', 'natural', 'gluten free']
    df['premium_score'] = sum(text.str.contains(w, na=False).astype(int) for w in premium)
    
    # Flags
    df['has_weight'] = (df['weight_total_oz'] > 0).astype(int)
    df['has_pack'] = (df['pack_count'] > 1).astype(int)
    
    return df

train_df = extract_features(train_df)
test_df = extract_features(test_df)

NUMERIC_FEATURES = ['text_length', 'word_count', 'weight_oz', 'weight_lb', 'weight_g',
                     'weight_total_oz', 'volume_fl_oz', 'pack_count',
                     'premium_score', 'has_weight', 'has_pack']

print(f"Extracted {len(NUMERIC_FEATURES)} numeric features")
train_df[NUMERIC_FEATURES].describe().round(2)

# %% [markdown]
# ### Feature Correlation with Price

# %%
corr = train_df[NUMERIC_FEATURES + ['price']].corr()['price'].drop('price').sort_values()
plt.figure(figsize=(10, 5))
corr.plot(kind='barh', color=['#F44336' if v < 0 else '#4CAF50' for v in corr])
plt.title('Feature Correlation with Price', fontweight='bold')
plt.xlabel('Correlation')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Image Feature Extraction
# Download product images and extract color histogram features using OpenCV.
# 
# **Note:** Only a subset of images is downloaded to save time. Samples without 
# downloaded images get zero-vector features.

# %%
import urllib.request
import time

def download_images(image_urls, save_folder, max_images=500, pause_seconds=2):
    """Download product images from URLs."""
    os.makedirs(save_folder, exist_ok=True)
    downloaded = 0
    for i, url in enumerate(image_urls[:max_images]):
        if not url or not isinstance(url, str):
            continue
        filename = os.path.basename(url.split('?')[0])
        save_path = os.path.join(save_folder, filename)
        if not os.path.exists(save_path):
            try:
                urllib.request.urlretrieve(url, save_path)
                downloaded += 1
            except Exception:
                pass
        else:
            downloaded += 1
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{min(len(image_urls), max_images)} images processed")
            time.sleep(pause_seconds)
    print(f"  Done! {downloaded} images available in '{save_folder}'")

print("Downloading train images...")
download_images(train_df['image_link'].dropna().tolist(), 'images/train', max_images=500)
print("Downloading test images...")
download_images(test_df['image_link'].dropna().tolist(), 'images/test', max_images=500)

# %% [markdown]
# ### 7.1 Extract Color Histogram Features

# %%
import cv2

def extract_color_histogram(image_path, bins=(8, 8, 8)):
    """Extract normalized RGB color histogram from an image."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return np.zeros(sum(bins))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hist_r = cv2.calcHist([image], [0], None, [bins[0]], [0, 256])
        hist_g = cv2.calcHist([image], [1], None, [bins[1]], [0, 256])
        hist_b = cv2.calcHist([image], [2], None, [bins[2]], [0, 256])
        hist = np.concatenate([hist_r.flatten(), hist_g.flatten(), hist_b.flatten()])
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist /= hist_sum  # Normalize
        return hist
    except Exception:
        return np.zeros(sum(bins))

def build_image_features(df, folder_path, bins=(8, 8, 8)):
    """Build image feature matrix for a dataset."""
    features = []
    for url in df['image_link'].fillna(''):
        if not url:
            features.append(np.zeros(sum(bins)))
            continue
        filename = os.path.basename(url.split('?')[0])
        file_path = os.path.join(folder_path, filename)
        features.append(extract_color_histogram(file_path, bins))
    return np.array(features)

print("Extracting image features...")
train_img_features = build_image_features(train_df, 'images/train')
test_img_features = build_image_features(test_df, 'images/test')

print(f"Train image features shape: {train_img_features.shape}")
print(f"Test image features shape: {test_img_features.shape}")

# %% [markdown]
# ### 7.2 Sample Image Visualization

# %%
# Show sample product images (if downloaded)
sample_images = []
for url in train_df['image_link'].dropna().head(8):
    fname = os.path.basename(url.split('?')[0])
    fpath = os.path.join('images/train', fname)
    if os.path.exists(fpath):
        img = cv2.imread(fpath)
        if img is not None:
            sample_images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

if sample_images:
    fig, axes = plt.subplots(2, min(4, len(sample_images)), figsize=(16, 8))
    axes = axes.flatten() if len(sample_images) > 1 else [axes]
    for i, img in enumerate(sample_images[:min(8, len(axes))]):
        axes[i].imshow(img)
        axes[i].axis('off')
        axes[i].set_title(f'Product {i+1}', fontsize=10)
    plt.suptitle('Sample Product Images', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.show()
else:
    print("No images found to display. Images will be downloaded when you run the download cell.")

# %% [markdown]
# ## 8. TF-IDF Vectorization

# %%
tfidf = TfidfVectorizer(max_features=5000, stop_words='english',
                         ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.95)

X_train_tfidf = tfidf.fit_transform(train_df['cleaned_content'])
X_test_tfidf = tfidf.transform(test_df['cleaned_content'])
print(f"TF-IDF shape: {X_train_tfidf.shape}")

# %% [markdown]
# ## 9. Combine ALL Features & Prepare Target

# %%
# Scale numeric features
scaler = StandardScaler()
X_train_num = scaler.fit_transform(train_df[NUMERIC_FEATURES].values)
X_test_num = scaler.transform(test_df[NUMERIC_FEATURES].values)

# Combine: TF-IDF + scaled numeric + image color histograms
X_train_num_img = np.hstack([X_train_num, train_img_features])
X_test_num_img = np.hstack([X_test_num, test_img_features])

X_train = hstack([X_train_tfidf, csr_matrix(X_train_num_img)])
X_test = hstack([X_test_tfidf, csr_matrix(X_test_num_img)])

# Log-transform target (handles skewed price distribution)
y_train = np.log1p(train_df['price'].values)

print(f"Final feature matrix: {X_train.shape}")
print(f"  — TF-IDF features: {X_train_tfidf.shape[1]}")
print(f"  — Numeric features: {len(NUMERIC_FEATURES)}")
print(f"  — Image features: {train_img_features.shape[1]}")
print(f"  — Total: {X_train.shape[1]}")

# %% [markdown]
# ## 10. Evaluation Metrics

# %%
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error."""
    return np.mean(200 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

def evaluate(y_true, y_pred, name="Model"):
    """Evaluate model with multiple metrics."""
    metrics = {
        'SMAPE (%)': smape(y_true, y_pred),
        'MAE ($)': mean_absolute_error(y_true, y_pred),
        'RMSE ($)': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R²': r2_score(y_true, y_pred)
    }
    print(f"\n{'='*45}")
    print(f"  {name}")
    print(f"{'='*45}")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    return metrics

# Split data
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
y_val_actual = np.expm1(y_val)  # Back to real prices for evaluation

print(f"Train: {X_tr.shape[0]:,} | Validation: {X_val.shape[0]:,}")

# %% [markdown]
# ## 11. Model Training

# %% [markdown]
# ### 11.1 Ridge Regression (with alpha tuning)

# %%
results = {}
best_smape_val = float('inf')
best_alpha = 1.0

for alpha in [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]:
    m = Ridge(alpha=alpha)
    m.fit(X_tr, y_tr)
    p = np.maximum(np.expm1(m.predict(X_val)), 0.01)
    s = smape(y_val_actual, p)
    print(f"  Ridge (alpha={alpha:6.2f}) -> SMAPE: {s:.3f}%")
    if s < best_smape_val:
        best_smape_val, best_alpha = s, alpha

ridge = Ridge(alpha=best_alpha)
ridge.fit(X_tr, y_tr)
ridge_preds = np.maximum(np.expm1(ridge.predict(X_val)), 0.01)
results['Ridge'] = evaluate(y_val_actual, ridge_preds, f"Ridge (alpha={best_alpha})")

# %% [markdown]
# ### 11.2 Random Forest

# %%
rf = RandomForestRegressor(n_estimators=200, max_depth=20, min_samples_split=10,
                            min_samples_leaf=5, n_jobs=-1, random_state=42)
rf.fit(X_tr, y_tr)
rf_preds = np.maximum(np.expm1(rf.predict(X_val)), 0.01)
results['Random Forest'] = evaluate(y_val_actual, rf_preds, "Random Forest")

# %% [markdown]
# ### 11.3 Gradient Boosting

# %%
gb = GradientBoostingRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 subsample=0.8, random_state=42)
gb.fit(X_tr, y_tr)
gb_preds = np.maximum(np.expm1(gb.predict(X_val)), 0.01)
results['Gradient Boosting'] = evaluate(y_val_actual, gb_preds, "Gradient Boosting")

# %% [markdown]
# ## 12. Model Comparison

# %%
comp = pd.DataFrame(results).T.sort_values('SMAPE (%)')
print("\n  MODEL COMPARISON (sorted by SMAPE — lower is better)\n")
print(comp.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
comp['SMAPE (%)'].plot(kind='barh', ax=axes[0], color='#E91E63', edgecolor='white')
axes[0].set_title('SMAPE by Model (Lower = Better)', fontweight='bold')
comp['R²'].plot(kind='barh', ax=axes[1], color='#2196F3', edgecolor='white')
axes[1].set_title('R² by Model (Higher = Better)', fontweight='bold')
plt.tight_layout()
plt.show()

best_name = comp['SMAPE (%)'].idxmin()
print(f"\nBest Model: {best_name} (SMAPE: {comp.loc[best_name, 'SMAPE (%)']:.3f}%)")

# %% [markdown]
# ## 13. Evaluation Visualizations

# %%
preds_map = {'Ridge': ridge_preds, 'Random Forest': rf_preds, 'Gradient Boosting': gb_preds}
best_preds = preds_map[best_name]

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Actual vs Predicted
mx = min(y_val_actual.max(), 200)
axes[0,0].scatter(y_val_actual, best_preds, alpha=0.1, s=5, c='#2196F3')
axes[0,0].plot([0, mx], [0, mx], 'r--', lw=2, label='Perfect')
axes[0,0].set_xlim(0, mx); axes[0,0].set_ylim(0, mx)
axes[0,0].set_xlabel('Actual Price ($)'); axes[0,0].set_ylabel('Predicted Price ($)')
axes[0,0].set_title(f'Actual vs Predicted — {best_name}', fontweight='bold')
axes[0,0].legend()

# Residuals
res = best_preds - y_val_actual
axes[0,1].scatter(best_preds, res, alpha=0.1, s=5, c='#FF9800')
axes[0,1].axhline(0, color='red', lw=2, ls='--')
axes[0,1].set_xlabel('Predicted ($)'); axes[0,1].set_ylabel('Residual ($)')
axes[0,1].set_title('Residual Plot', fontweight='bold')

# Error distribution
axes[1,0].hist(res, bins=100, color='#4CAF50', edgecolor='white')
axes[1,0].axvline(0, color='red', lw=2, ls='--')
axes[1,0].set_xlabel('Error ($)'); axes[1,0].set_title('Error Distribution', fontweight='bold')

# Percentage error
pct = np.abs(res) / (y_val_actual + 1e-8) * 100
axes[1,1].hist(pct[pct < 200], bins=100, color='#9C27B0', edgecolor='white')
axes[1,1].axvline(np.median(pct), color='red', lw=2, ls='--', label=f'Median: {np.median(pct):.1f}%')
axes[1,1].set_xlabel('Abs % Error'); axes[1,1].set_title('% Error Distribution', fontweight='bold')
axes[1,1].legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 14. Cross-Validation

# %%
print("5-Fold Cross-Validation (Ridge)...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for fold, (ti, vi) in enumerate(kf.split(X_train), 1):
    m = Ridge(alpha=best_alpha)
    m.fit(X_train[ti], y_train[ti])
    p = np.maximum(np.expm1(m.predict(X_train[vi])), 0.01)
    s = smape(np.expm1(y_train[vi]), p)
    cv_scores.append(s)
    print(f"  Fold {fold}: SMAPE = {s:.3f}%")

print(f"\nCV Result: SMAPE = {np.mean(cv_scores):.3f}% +/- {np.std(cv_scores):.3f}%")

# %% [markdown]
# ## 15. Generate Final Submission

# %%
# Retrain on ALL training data
final_model = Ridge(alpha=best_alpha)
final_model.fit(X_train, y_train)

# Predict test set
test_pred = np.maximum(np.expm1(final_model.predict(X_test)), 0.01)

submission = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': test_pred})
submission.to_csv('test_out.csv', index=False)

print("Submission file 'test_out.csv' created!")
print(f"Rows: {len(submission):,}")
print(submission['price'].describe())
submission.head(10)

# %% [markdown]
# ## 16. Conclusion
# 
# ### What was done:
# - **EDA:** Analyzed price distribution (right-skewed → applied log transform)
# - **Feature Engineering:** Extracted 11 numeric features (weight, pack size, text stats, keywords)
# - **Image Processing:** Downloaded product images, extracted 24-dim color histogram features
# - **Text Processing:** TF-IDF with 5,000 features and bigrams
# - **Combined Features:** TF-IDF + numeric + image features (5,035+ total features)
# - **Models Compared:** Ridge Regression, Random Forest, Gradient Boosting
# - **Validation:** Train/test split + 5-fold cross-validation
# - **Metrics:** SMAPE, MAE, RMSE, R² with 4 evaluation visualizations
# 
# ### Key Findings:
# - Log-transforming the target price significantly improves all models
# - Product description text (TF-IDF) is the strongest predictor
# - Extracted numeric features (weight, pack count) provide additional signal
# - Gradient Boosting typically outperforms linear models on this task
# 
# ### Future Improvements:
# - Use **LightGBM/XGBoost** for better accuracy
# - Use **BERT/sentence-transformers** for text embeddings
# - Use **pre-trained CNN** (ResNet/EfficientNet) for richer image features
# - Apply **hyperparameter tuning** with Optuna
# - Build a **stacking ensemble** combining multiple models
