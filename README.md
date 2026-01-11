# Fraud Detection - Machine Learning Pipeline

**Nama:** Wilhelmina Arlene S  
**NIM:** 1103223046

## Deskripsi Proyek

Proyek ini merupakan implementasi end-to-end machine learning pipeline untuk mendeteksi transaksi online yang berpotensi fraudulent menggunakan berbagai algoritma klasifikasi tradisional.

## Tujuan

Membangun sistem prediksi probabilitas transaksi online yang bersifat fraudulent dengan menggunakan pendekatan machine learning tradisional, serta membandingkan performa berbagai algoritma untuk mendapatkan model terbaik.

## Dataset

- **Sumber:** Fraud Transaction Dataset dari Google Drive
- **File:**
  - train_transaction.csv (training data)
  - test_transaction.csv (testing data)
- **Sampling:** 100,000 samples untuk efisiensi (stratified sampling)
- **Target Variable:** isFraud (0 = Normal, 1 = Fraud)
- **Features:** Multiple numerical dan categorical features
- **Class Imbalance:** Dataset highly imbalanced (fraud cases << normal cases)

## Metodologi

### 1. Data Loading

- Download dataset dari Google Drive menggunakan gdown
- Memory optimization:
  - Konversi float64 ke float32
  - Konversi int64 ke int32
- Stratified sampling untuk mempertahankan class balance

### 2. Exploratory Data Analysis (EDA)

- **Target Variable Analysis:**
  - Distribusi kelas (Normal vs Fraud)
  - Visualisasi class imbalance
  - Analisis persentase fraud cases
- **Missing Values Analysis:**
  - Identifikasi kolom dengan missing values
  - Perhitungan persentase missing per kolom
- **Feature Type Identification:**
  - Numerical features
  - Categorical features

### 3. Data Preprocessing

#### a. Feature-Target Separation

- Pemisahan features (X) dan target (y)
- Penghapusan TransactionID dari features

#### b. Missing Value Handling

- **Numerical features:** Imputation dengan median
- **Categorical features:** Imputation dengan nilai 'Unknown'

#### c. Categorical Encoding

- Label Encoding untuk categorical features
- Encoding konsisten antara train dan test set

#### d. Train-Validation Split

- 80% training, 20% validation
- Stratified split untuk mempertahankan class distribution
- Random state = 42

#### e. Class Imbalance Handling

- **SMOTE (Synthetic Minority Over-sampling Technique)**
- Sampling ratio optimized untuk memory efficiency
- k_neighbors = 5

#### f. Feature Scaling

- StandardScaler untuk normalisasi features
- Fit pada training set, transform pada validation dan test set

### 4. Model Building & Training

Model yang diimplementasikan:

1. **Logistic Regression**

   - max_iter = 1000
   - Baseline linear model

2. **Random Forest Classifier**

   - n_estimators = 100
   - Ensemble tree-based model
   - n_jobs = -1 (parallel processing)

3. **XGBoost Classifier**
   - n_estimators = 100
   - Gradient boosting algorithm
   - eval_metric = 'logloss'

### 5. Model Evaluation

Metrik evaluasi yang digunakan:

- **Accuracy** - Overall correctness
- **Precision** - Positive predictive value
- **Recall** - Sensitivity/True positive rate
- **F1-Score** - Harmonic mean of precision and recall
- **ROC-AUC** - Area under ROC curve

Evaluasi dilakukan pada validation set untuk membandingkan performa model.

### 6. Model Comparison & Visualization

Perbandingan komprehensif meliputi:

- Comparison table untuk semua metrik
- Visualisasi perbandingan performa
- Identifikasi best model berdasarkan multiple metrics
- Confusion matrix analysis
- ROC curve comparison

## Hasil

Sistem berhasil mengimplementasikan 3 algoritma klasifikasi berbeda dengan handling yang tepat untuk imbalanced dataset. Model terbaik dipilih berdasarkan kombinasi metrik F1-Score dan ROC-AUC untuk balanced performance antara precision dan recall.

## Tools & Libraries

- **Python 3.x**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Matplotlib & Seaborn** - Data visualization
- **Scikit-learn:**
  - Models: LogisticRegression, RandomForestClassifier, GradientBoostingClassifier, SVC, KNeighborsClassifier
  - Preprocessing: StandardScaler, LabelEncoder, SimpleImputer
  - Metrics: accuracy, precision, recall, f1_score, confusion_matrix, ROC-AUC
  - Model selection: train_test_split, GridSearchCV
- **XGBoost** - Gradient boosting library
- **Imbalanced-learn (imblearn)** - SMOTE for class balancing
- **Joblib** - Model serialization
- **gdown** - Google Drive file download

## Struktur Notebook

1. Package Installation
2. Data Loading & Memory Optimization
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Model Building & Training
6. Model Evaluation & Comparison
7. Visualization & Analysis

## Catatan Implementasi

- **Memory Optimization:** Critical untuk dataset besar
- **Stratified Sampling:** Mempertahankan proporsi kelas
- **SMOTE:** Essential untuk handling class imbalance
- **Feature Scaling:** Penting untuk model berbasis distance
- **Cross-validation:** Dapat ditambahkan untuk robust evaluation
- **Hyperparameter Tuning:** GridSearchCV tersedia untuk optimization

## Challenges & Solutions

1. **Class Imbalance:**

   - Solution: SMOTE with optimized sampling ratio

2. **Large Dataset:**

   - Solution: Sampling + memory optimization + dtype conversion

3. **Missing Values:**

   - Solution: Appropriate imputation strategy per feature type

4. **Categorical Features:**
   - Solution: Label encoding dengan consistent mapping

## Kesimpulan

Proyek ini mendemonstrasikan implementasi lengkap fraud detection system dengan pendekatan machine learning tradisional. Pipeline mencakup data preprocessing yang komprehensif, handling class imbalance, training multiple models, dan evaluasi dengan berbagai metrik. Sistem ini dapat digunakan sebagai baseline untuk fraud detection dan dapat dikembangkan lebih lanjut dengan deep learning approaches atau ensemble methods yang lebih advanced.
