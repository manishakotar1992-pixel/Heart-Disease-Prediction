Heart Disease Detection

A machine learning project that predicts whether a patient may be at
risk of heart disease based on basic medical test values.

Live app: Coming soon
Dataset: Heart Disease Dataset (Kaggle)

Problem

Heart disease is a serious health problem. Identifying possible risk
early can help people seek medical advice. This project uses machine
learning to predict whether a patient may have heart disease based on
the medical details provided.

Data

-   Dataset file: heart.csv
-   Dataset source: Heart Disease Dataset from Kaggle
-   The dataset contains patient medical details and a target column
    used for prediction.
-   Input features may include age, cholesterol, chest pain type, blood
    pressure and other medical measurements.
-   The exact number of rows, columns and target values should be added
    after checking heart.csv.

What I did

1.  Explored the dataset using pandas.
2.  Analysed medical features such as age, cholesterol and chest pain
    type in relation to the target.
3.  Prepared the data by handling categorical values, scaling features
    where required, and splitting it into training and testing sets.
4.  Trained three machine learning models: Logistic Regression,
    K-Nearest Neighbours (KNN) and Random Forest.
5.  Compared the models using accuracy, recall and ROC-AUC.
6.  Saved the selected model and built a Streamlit application to make
    predictions from user-entered medical values.

Charts

Add your project charts in the images/ folder and update the image names
below.

[Age, cholesterol and chest pain analysis]

[Model comparison]

[Confusion matrix]

Results

Add the actual results from your model evaluation. Do not enter
estimated values.

  Model                     Accuracy       Recall      ROC-AUC
  --------------------- ------------ ------------ ------------
  Logistic Regression     Add result   Add result   Add result
  KNN                     Add result   Add result   Add result
  Random Forest           Add result   Add result   Add result

Best model: Add the model that performed best on your test data and
explain why, considering recall and ROC-AUC as well as accuracy.

My findings

-   Age, cholesterol and chest pain type were explored to understand
    their relationship with the heart disease target.
-   Three machine learning models were trained and compared using
    accuracy, recall and ROC-AUC.
-   Add two or three findings from your actual charts and model results.

App

The Streamlit app allows a user to enter medical details and receive a
model prediction about the possibility of heart disease.

[Heart Disease Detection app]

Important: This application is for educational purposes only. It is not
a medical device and cannot diagnose heart disease. The prediction
should not replace advice, diagnosis or treatment from a qualified
healthcare professional.

How to run

Install the required Python libraries:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py

Files

-   heart_disease_detection.ipynb – notebook for data loading,
    exploration, preprocessing, model training and evaluation.
-   app.py – Streamlit application.
-   heart.csv – heart disease dataset.
-   heart_model.pkl – saved trained model (use your actual model
    filename).
-   scaler.pkl – saved scaler, if scaling is used by the selected model.
-   requirements.txt – required Python libraries.
-   images/ – project charts and app screenshot.

Tools

Python, pandas, scikit-learn, Matplotlib, Seaborn, Streamlit, Jupyter
Notebook and GitHub.

Project plan

-   Milestone 1: Exploratory data analysis of age, cholesterol and chest
    pain type against the target.
-   Milestone 2: Scaling, encoding and train-test split.
-   Milestone 3: Train Logistic Regression, KNN and Random Forest;
    compare accuracy, recall and ROC-AUC.
-   Milestone 4: Build a Streamlit heart disease risk checker with a
    clear medical disclaimer.
-   Milestone 5: Prepare the project report, GitHub repository and
    demonstration.

Advanced goal: Explain individual predictions using SHAP values, if time
and project requirements allow.

Built by [Your Name], [Your Course/College], during [Project
Training/Academic Year].
