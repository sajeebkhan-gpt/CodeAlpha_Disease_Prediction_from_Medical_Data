# Heart Disease Prediction System

## CodeAlpha Machine Learning Internship

This project is completed as part of the **CodeAlpha Machine Learning Internship**.

## Project Overview

The **Heart Disease Prediction System** is a machine learning project that predicts the possibility of heart disease based on patient health data.

The model uses medical features such as age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG result, maximum heart rate, exercise-induced angina, oldpeak, slope, number of major vessels, and thalassemia.

This project is created for educational purposes only and should not be used for real medical diagnosis.

## Objective

The main objective of this project is to build a machine learning model that can classify whether a patient has a high or low possibility of heart disease using structured medical data.

## Dataset

The dataset used in this project is a Heart Disease dataset containing **1025 records** and **14 columns**.

### Features

- age
- sex
- cp
- trestbps
- chol
- fbs
- restecg
- thalach
- exang
- oldpeak
- slope
- ca
- thal

### Target

- target

Where:

- 0 = Low possibility of heart disease
- 1 = High possibility of heart disease

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models Used

The following models were trained and compared:

- Logistic Regression
- Random Forest Classifier
- Support Vector Machine

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 79.51% |
| Random Forest | 98.54% |
| SVM | 81.46% |

The best performing model was:

**Random Forest Classifier**

Best Accuracy:

**98.54%**

## Project Workflow

1. Data Collection
2. Data Preprocessing
3. Feature and Target Selection
4. Train-Test Split
5. Feature Scaling
6. Model Training
7. Model Evaluation
8. Best Model Selection
9. Model Saving
10. Streamlit Web App Development

## Project Structure

```text
CodeAlpha_Disease_Prediction_from_Medical_Data/
│
├── dataset/
│   └── heart.csv
│
├── notebook/
│
├── screenshots/
│   └── prediction_result.png
│
├── app.py
├── train_model.py
├── heart_disease_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── LICENSE
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone your-repository-link
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_Disease_Prediction_from_Medical_Data
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```bash
venv\Scripts\Activate
```

If activation is blocked, run:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```bash
venv\Scripts\Activate
```

### 5. Install Requirements

```bash
pip install -r requirements.txt
```

### 6. Train the Model

```bash
python train_model.py
```

### 7. Run the Streamlit App

```bash
streamlit run app.py
```

## Screenshot

### Prediction Result

![Prediction Result](screenshots/prediction_result.png)

## Important Note

This project is for educational purposes only. It is not intended for real medical diagnosis or professional healthcare decision-making.

## Author

**Sajeeb Khan**

