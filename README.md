# Diabetes Classification Project

## Student Information

- **Course:** BDA700 Health Analytics
- **Project:** Milestone 2
- **Group:** 5
- **Students:**
  - Polina Ignatova (150019222)
  - Julienne Sanchez (160663233)

## Dataset

The Pima Indians Diabetes dataset was used to develop a Machine Learning classification model. It contains 768 observations and 8 input features related to patient health measurements.

The target variable, `Outcome`, indicates whether a patient was diagnosed with diabetes.

The target classes are:

- **0:** No Diabetes
- **1:** Diabetes

There are 500 patients without diabetes and 268 with diabetes, so `class_weight="balanced"` was used when training the model.

Some measurements were not recorded and are stored as 0: Insulin (374 patients), SkinThickness (227), BloodPressure (35), BMI (11) and Glucose (5).

The original data comes from the National Institute of Diabetes and Digestive and Kidney Diseases. It includes only Pima Indian women aged 21 and over, so the model may not work as well for other groups.

### Input Features

| Feature | Description |
|---|---|
| Pregnancies | Number of times the patient has been pregnant. |
| Glucose | Plasma glucose concentration (mg/dL). |
| BloodPressure | Diastolic blood pressure (mm Hg). |
| SkinThickness | Triceps skinfold thickness (mm). |
| Insulin | 2-hour serum insulin (µU/mL). |
| BMI | Body Mass Index (kg/m²). |
| DiabetesPedigreeFunction | A score related to the patient's family history of diabetes. |
| Age | Patient's age in years. |

## Model Development

Logistic Regression was selected as the classification algorithm for this project. It is a supervised Machine Learning algorithm used to estimate the probability of an observation belonging to a particular class.

Before training, the dataset was preprocessed to handle missing values and prepare the features for model development.

The following preprocessing steps were performed:

1. **Missing Value Handling:** Zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI were treated as missing values.
2. **Train-Test Split:** The dataset was divided into 80% training (614 patients) and 20% testing (154 patients), stratified so both sets keep about 35% diabetes cases.
3. **Imputation:** Missing values were replaced using the median of each feature in the training set.
4. **Feature Scaling:** StandardScaler was used to standardize the numerical features.

A Scikit-learn Pipeline was created to combine the preprocessing steps and Logistic Regression model into one workflow. This ensures that the same preprocessing operations are applied when making predictions using new patient information.

The final trained Pipeline was saved using Joblib as `classification_model.joblib` and used in the Streamlit application.

### Model Selection

Logistic Regression and Random Forest were compared with 5-fold cross-validation on the training set. The models were ranked by F1 score, rounded to three decimals. Both scored 0.672 (0.6724 and 0.6716 before rounding), so ROC-AUC decided (0.844 and 0.831). Logistic Regression also had higher recall (0.701 and 0.668) and is easier to interpret, while Random Forest had slightly higher accuracy (0.772 and 0.762) and precision (0.676 and 0.649).

## Model Evaluation

The model was evaluated using the testing dataset to assess its classification performance.

The following evaluation metrics were used:

| Metric | Description |
|---|---|
| Accuracy | Measures the proportion of correctly classified observations. |
| Precision | Measures how many predicted positive cases were actually positive. |
| Recall | Measures how many actual positive cases were correctly identified. |
| F1-Score | Combines precision and recall into one metric. |
| ROC-AUC | Measures how well the model separates the two classes across all cut-off points. |
| Confusion Matrix | Shows the number of correct and incorrect predictions for each class. |

### Model Performance

| Evaluation Metric | Result |
|---|---|
| Accuracy | 0.734 |
| Precision | 0.603 |
| Recall | 0.704 |
| F1-Score | 0.650 |
| ROC-AUC | 0.813 |

### Confusion Matrix

<img src="figures/confusion_matrix.png" alt="Confusion matrix" width="500">

| | Predicted No Diabetes | Predicted Diabetes |
|---|---|---|
| **Actual No Diabetes** | 75 | 25 |
| **Actual Diabetes** | 16 | 38 |

The model found 38 of the 54 patients with diabetes and correctly classified 75 of the 100 patients without it. It missed 16 patients with diabetes, so the application should not be used as a diagnosis. The test set is small (154 patients), so results on other patients may differ.

### Feature Importance

<img src="figures/feature_importance.png" alt="Logistic Regression coefficients" width="700">

The chart shows the Logistic Regression coefficients. The features were standardized, so a longer bar means a stronger effect on the prediction. Red bars increase the estimated probability of diabetes and blue bars decrease it.

Glucose has the strongest effect, about 1.7 times larger than BMI, which comes second. Pregnancies, DiabetesPedigreeFunction and Age also increase the probability. Insulin, BloodPressure and SkinThickness have almost no effect, partly because many Insulin and SkinThickness values were missing and partly because they carry much of the same information as Glucose and BMI.

## Streamlit Application

### Application Overview

The Diabetes Risk Classification application is a web-based application created using Streamlit. It uses the Logistic Regression model trained on the Pima Indians Diabetes dataset to predict whether a patient has diabetes based on their health information.

Users can enter the patient's information and get a prediction along with the estimated probability of diabetes.

### Streamlit Application Link

https://diabetes-classification-group5.streamlit.app

### How to Use the Application

1. Open the Streamlit application using the link above.
2. Enter the patient's information in the Patient Information section.
3. Fill in all eight required input fields.
4. Click the **Predict** button.
5. The application will display the prediction result and the estimated probability of diabetes.
6. If user requires a new prediction for a different set of inputs, clicking the clear function will reset the values to 0.

### Input Features

Similar to the input features within the dataset, the application requires the following information:

| Feature | Description |
|---|---|
| Pregnancies | Number of times the patient has been pregnant. |
| Glucose | Plasma glucose concentration (mg/dL). |
| Blood Pressure | Diastolic blood pressure (mm Hg). |
| Skin Thickness | Triceps skinfold thickness (mm). |
| Insulin | 2-hour serum insulin (µU/mL). |
| BMI | Body Mass Index (kg/m²). |
| Diabetes Pedigree Function | A score related to the patient's family history of diabetes. |
| Age | Patient's age in years (21 or older). |

**Note:** For Glucose, Blood Pressure, Skin Thickness, Insulin, and BMI, entering 0 will be treated as a missing value and replaced with the median from the training data. Pregnancies can be entered as 0 since it is a valid value. The application accepts only patients aged 21 or older, because the model was trained on women in that age group.

### Prediction Results

After clicking Predict, the application will display one of two results:

- **Diabetes:** The model predicts that the patient belongs to the diabetes class.
- **No Diabetes:** The model predicts that the patient belongs to the non-diabetes class.

The application also displays the model-estimated probability of diabetes as a percentage, along with a progress bar that visually represents the estimated probability. This percentage is generated by the trained Logistic Regression model based on the patient's input measurements. It represents the model's estimated probability of belonging to the diabetes class, rather than a confirmed clinical risk estimate.

### Disclaimer

This application is for educational purposes only. The predictions are based on the trained Machine Learning model and should not be considered a medical diagnosis. Users should consult a healthcare professional for proper medical advice and assessment.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run classification_app.py
```

## Project Files

| File | Description |
|---|---|
| `classification_app.py` | Streamlit application source code. |
| `classification_model.joblib` | Saved Logistic Regression Pipeline. |
| `model_training.ipynb` | Notebook containing data preprocessing, model training, and evaluation. |
| `diabetes_original.csv` | Dataset used in the notebook. |
| `figures/` | Charts saved from the notebook. |
| `requirements.txt` | Required Python libraries and dependencies. |
| `README.md` | Project documentation.
