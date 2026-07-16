# heart-disease-prediction-with-machine-learning
# 🫀 Heart Disease Prediction Project

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Heart%20Failure%20Clinical-green)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)

## 📝 Project Overview
This project aims to design and build advanced Machine Learning classification models to predict the presence of **Heart Disease** based on clinical and physiological patient indicators. The clinical dataset was analyzed and transformed into a highly optimized, clinically safe pipeline, prioritizing performance metrics like **Recall** to minimize False Negatives.

---

## 📊 Dataset Features Explanation

| Feature | Type | Description | Additional Notes |
| :--- | :--- | :--- | :--- |
| **Age** | Numerical | Age of the patient | |
| **Sex** | Categorical | Sex of the patient (M: Male / F: Female) | |
| **ChestPainType** | Categorical | **TA**: Typical Angina (high cardiac likelihood) <br> **ATA**: Atypical Angina <br> **NAP**: Non-Anginal Pain <br> **ASY**: Asymptomatic (silent symptoms) | Crucial symptom for early cardiac diagnosis |
| **RestingBP** | Numerical | Resting blood pressure (mm Hg) | Normal: <120, Elevated: 120-129, Stage 1 Hypertension: 130-139, Stage 2: 140+ |
| **Cholesterol** | Numerical | Serum cholesterol (mg/dL) | Normal: <200, Borderline: 200-239, High: 240+ (major risk factor for atherosclerosis) |
| **FastingBS** | Binary | Fasting blood sugar: <br> • **0**: Normal (< 120 mg/dL) <br> • **1**: Elevated (> 120 mg/dL) | |
| **RestingECG** | Categorical | **Normal**: Normal ECG <br> **ST**: ST-T wave abnormality <br> **LVH**: Left Ventricular Hypertrophy | Clinical indicator of chronic heart strain |
| **MaxHR** | Numerical | Maximum heart rate achieved during stress test | Decreases with age |
| **ExerciseAngina** | Binary | Exercise-induced angina (Y: Yes / N: No) | |
| **Oldpeak** | Numerical | ST depression induced by exercise relative to rest | Key diagnostic marker for ischemia |
| **ST_Slope** | Categorical | **Up**: Upsloping (typically normal) <br> **Flat**: Flat (associated with coronary artery disease) <br> **Down**: Downsloping (strong indicator of ischemia) | |
| **HeartDisease** | **Target** | Presence of heart disease: <br> • **0**: Healthy <br> • **1**: Diagnosed with Heart Disease | **The Target Variable (Classification Task)** |

---

## 🛠️ Data Pipeline & Preprocessing

1. **Exploratory Data Analysis (EDA):**
   - Analyzed dataset structure (`shape`, `info`, and `describe`).
   - Investigated target class distributions (Percentage of Disease vs. Healthy).
   - Plotted value distributions and identified anomalies using `Seaborn` and `Plotly` (e.g., Cholesterol, RestingBP, Oldpeak).

2. **Handling Anomalies and Missing Values:**
   - Identified physiological anomalies such as `0` values in Cholesterol and RestingBP.
   - Replaced `0` values in Cholesterol with the median value (`Median`).
   - Removed records containing `0` values in RestingBP since they are physiologically impossible.

3. **Categorical Encoding:**
   - Applied `LabelEncoder` for binary variables (`Sex`, `ExerciseAngina`).
   - Applied `One-Hot Encoding` via `pd.get_dummies` for multi-category features (`ST_Slope`, `RestingECG`, `ChestPainType`).

4. **Feature Scaling:**
   - Used `StandardScaler` to scale numerical columns (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`), ensuring stability for distance-sensitive algorithms like SVM and KNN.

---

## 🤖 Machine Learning Models Trained

The following classification algorithms were implemented and compared:
- **Logistic Regression**
- **K-Nearest Neighbors (KNN)** (Hyperparameter tuned to $k = 13$)
- **Decision Tree Classifier**
- **Random Forest Classifier**
- **Extra Trees Classifier**
- **Support Vector Classifier (SVC)** with various kernels (Linear, RBF, Poly, Sigmoid)

---

## 📈 Model Evaluation & Comparison

All trained models were evaluated and ranked based on their Test Accuracy, Generalization Gap (Overfitting check), Recall (Clinical Safety), Precision, F1-Score, and Area Under the ROC Curve (AUC):

| Model | Train Accuracy | Test Accuracy | Overfitting Gap | Overfitting? | Avg Recall | Avg Precision | Avg F1-Score | AUC Score | _FN (False Negatives)_ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVC (RBF)** | 86.88% | 88.04% | 1.16% | No | 88.0% | 88.0% | 88.0% | 87.89% | 12 |
| **Logistic Regression** | 85.39% | 86.96% | 1.57% | No | 87.0% | 87.0% | 87.0% | 86.83% | 14 |
| **Random Forest** | 89.21% | 86.96% | 2.25% | No | 86.5% | 87.0% | 87.0% | 86.51% | 11 |
| **Extra Trees** | 86.38% | 86.41% | 0.03% | No | 86.0% | 86.5% | 86.0% | 85.95% | 12 |
| **SVC (Linear)** | 85.53% | 86.41% | 0.88% | No | 86.0% | 86.5% | 86.0% | 86.06% | 15 |
| **KNN (k=13)** | 85.12% | 85.33% | 0.21% | No | 85.0% | 85.5% | 85.0% | 84.97% | 16 |
| **Decision Tree** | 85.39% | 83.70% | 1.69% | No | 83.0% | 84.0% | 83.5% | 83.21% | 20 |
| **SVC (Poly)** | 85.93% | 82.61% | 3.32% | No | 81.5% | 83.5% | 82.0% | 81.42% | 24 |
| **SVC (Sigmoid)** | 78.43% | 76.63% | 1.80% | No | 76.5% | 76.5% | 76.5% | 76.35% | 24 |

---

## 🏆 The Champion Model

📌 **Winner Model: `SVC (RBF Kernel)`**

### **Clinical & Technical Selection Rationale:**
1. **Optimal Clinical Balance:** The model achieved a top-tier **Test Accuracy of 88.04%** while maintaining highly stable performance across training and test splits with an incredibly low overfitting gap of **1.16%**.
2. **High Sensitivity (Recall):** It yields a high **Avg Recall of 88.0%** and an **AUC of 87.89%**. This combination minimizes the critical diagnostic risk of missing sick patients (lowering False Negatives), making it the most clinically safe and reliable model for medical diagnostics assistant applications.

---

## 💻 How to Run

### 1. Prerequisites
Ensure you have the required packages installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn plotly
