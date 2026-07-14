# 🩺 Diabetes Predictor

A Machine Learning project that predicts diabetes using Logistic Regression and Random Forest with 5-Fold Cross Validation.

## 📊 Dataset
- 768 patient records (Pima Indians Diabetes Database)
- Source: Kaggle / UCI ML Repository

## 🔍 Features Used
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

## 🎯 Target
- Outcome: 0 (No Diabetes) / 1 (Diabetes)

## ⚙️ Tech Stack
- Python
- Pandas
- Scikit-learn
- NumPy

## 📈 Model Comparison
| Model | CV Mean | Test Accuracy |
|-------|---------|---------------|
| Logistic Regression | 77.0% | 77.2% |
| Random Forest | 77.5% | 76.6% |

## 🔄 ML Pipeline
1. Data Loading & Exploration
2. Missing Value Treatment (0 → Mean)
3. Train Test Split (80/20)
4. Feature Scaling (StandardScaler)
5. 5-Fold Cross Validation
6. Model Comparison
7. Evaluation (Confusion Matrix, Classification Report)

## 💡 Key Learnings
- Cross Validation gives more reliable accuracy than single train/test split
- Dataset size matters — Random Forest needs more data to outperform
- In medical models, Recall matters more than Accuracy!
