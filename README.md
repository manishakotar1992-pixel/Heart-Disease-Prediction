# Heart Disease Detection Using Machine Learning

A machine learning application that predicts whether a person may have heart disease or not based on their medical details.

**Application:** Streamlit Web Application  
**Dataset:** Heart Disease Dataset (`heart.csv`)  
**Task:** Binary Classification

## 1. Problem Statement

Heart disease is one of the major health problems affecting people. Identifying the possibility of heart disease at an early stage is important. This project uses machine learning algorithms to analyse patient medical information and predict whether heart disease may be present or not.

## 2. Objectives

- To analyse the heart disease dataset.
- To understand different medical features.
- To train and compare machine learning classification models.
- To identify the best-performing model.
- To develop a simple web application for heart disease prediction.

## 3. Dataset

**Dataset name:** Heart Disease Dataset

**File name:** heart.csv

**Dataset size:** 1025 rows and 14 columns before removing duplicates.

**Input features:** 13 medical features.

**Target column:** target

The dataset contains the following features:

- Age
- Sex
- Chest Pain Type (cp)
- Resting Blood Pressure (trestbps)
- Cholesterol (chol)
- Fasting Blood Sugar (fbs)
- Resting ECG (restecg)
- Maximum Heart Rate (thalach)
- Exercise Induced Angina (exang)
- Oldpeak
- Slope
- Major Vessels (ca)
- Thalassemia (thal)

**Target values:**
- 0 – No Heart Disease
- 1 – Heart Disease

## 4. Data Preparation

The dataset was loaded using Pandas.

- Checked missing values.
- Identified duplicate records.
- Removed duplicate records using `drop_duplicates()`.
- Converted target values into meaningful labels.
- Separated input features and target values.
- Applied StandardScaler for feature scaling.

After removing duplicate records, the dataset contained 302 rows and 14 columns.

## 5. Machine Learning Models

Three machine learning classification algorithms were used:

1. **Naive Bayes:** Predicts the possibility of heart disease using probability.
2. **Logistic Regression:** Classifies patients into heart disease or no heart disease.
3. **Linear SVM:** Finds the best decision boundary to classify patients into two categories.

## 6. Model Results

The models were evaluated using accuracy, precision, recall and F1-score.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Linear SVM | 0.820 | 0.824 | 0.848 | 0.836 |
| Naive Bayes | 0.787 | 0.794 | 0.818 | 0.806 |
| Logistic Regression | 0.787 | 0.794 | 0.818 | 0.806 |

**Best Model:** Linear SVM

Linear SVM achieved the highest F1-score of 0.836 and an accuracy of 82%. Therefore, it was selected as the best-performing model in this experiment.

## 7. Application

The project uses Streamlit to create a simple web application.

Users can enter the following patient details:

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise Induced Angina
- Oldpeak
- Slope
- Major Vessels
- Thalassemia

After entering the details, users can click the **Predict Heart Disease** button.

The application displays one of the following results:

- **Heart Disease:** The model predicts possible presence of heart disease.
- **No Heart Disease:** The model predicts no heart disease.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## 9. Project Files

- `Heart-disease-modeling.ipynb` – Used for data analysis, training and testing machine learning models.
- `app/app.py` – Main Streamlit application.
- `app/heart_disease_model.pkl` – Saved trained machine learning model.
- `app/scaler.pkl` – Saved feature scaling object.
- `requirements.txt` – Contains the required Python libraries.
- `heart.csv` – Heart disease dataset used for model development.

## 10. Installation and Execution

### Step 1: Install required libraries

Open the terminal and navigate to the app folder:

```bash
cd /d "C:\Users\Dell\Desktop\Heart-Disease-Prediction\app"
```

Install the required libraries:

```bash
pip install -r ..\requirements.txt
```

### Step 2: Run the Streamlit application

```bash
streamlit run app.py
```

### Step 3: Open the application

The application will open in your web browser.

Enter the patient's medical details and click the Predict Heart Disease button to view the prediction.

## 11. Conclusion

The Heart Disease Detection project was developed using machine learning classification algorithms. Different models were trained and compared to identify the best-performing model. Linear SVM achieved the highest F1-score among the tested models. The Streamlit application provides a simple interface to enter medical details and view the model's prediction.

## 12. Limitations

- Prediction depends on the quality of the dataset.
- The model uses a limited number of medical features.
- Predictions may not be accurate for every patient.
- The application cannot replace professional medical diagnosis.

## 13. Future Work

- Use larger and more updated medical datasets.
- Improve prediction performance.
- Include additional medical features.
- Develop a mobile application.
- Explore advanced machine learning and deep learning algorithms.

**Disclaimer:** This project is developed for educational purposes only. It is not a medical diagnosis system and should not replace professional medical advice.
