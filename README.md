# 💶 ONCFM • Counterfeit Banknote Detection with Python

Welcome to the **ONCFM Counterfeit Banknote Detection Project**, a machine learning project focused on identifying whether euro banknotes are genuine or counterfeit based on geometric measurements.

This project was developed for the **Organisation nationale de lutte contre le faux-monnayage (ONCFM)**, a fictional public organization aiming to automate the detection of counterfeit banknotes.

The full workflow was built in Python, from data exploration and missing value reconstruction to model comparison, final model selection, and deployment through a standalone prediction script.

---

## 🚀 Project Access

🌐 **Rendered Notebook • GitHub Pages**  
➡️ <a href="https://stephane-oc.github.io/ofcm-detection-faux-billets/" target="_blank" rel="noopener noreferrer">Open the HTML notebook</a>

📘 **Main Notebook • Source on GitHub**  
➡️ <a href="https://github.com/Stephane-OC/ofcm-detection-faux-billets/blob/main/ONCFM_detection_faux_billets.ipynb" target="_blank" rel="noopener noreferrer">Open the Jupyter notebook</a>

🐍 **Prediction Application Script**  
➡️ `application_detection_billets.py`

📦 **Trained Model**  
➡️ `modele_detection_faux_billets.joblib`

📄 **Input Data**

• `data/billets.csv`  
• `data/billets_production.csv`

📁 **Generated Production Outputs**

• `data/outputs/predictions_billets_production.csv`  
• `data/outputs/predictions_billets_production_script.csv`

🧪 **External Test Files**

• Test inputs are placed in `data/tests/inputs/`  
• Test outputs are generated in `data/tests/outputs/`  
• Example output: `data/tests/outputs/predictions_billets_production.csv`

---

## 📌 Project Overview

The ONCFM wants to provide its teams with a machine learning application capable of predicting whether a scanned banknote is genuine or counterfeit.

Each banknote is described using six geometric measurements:

• `diagonal`  
• `height_left`  
• `height_right`  
• `margin_low`  
• `margin_up`  
• `length`

The goal is to build a model able to classify banknotes automatically based only on these measurements.

The project includes:

• exploratory data analysis  
• data quality checks  
• missing value reconstruction with linear regression  
• supervised machine learning models  
• unsupervised clustering with K-means  
• model comparison  
• final model selection  
• production-ready prediction script  
• prediction on a production CSV file

---

## 🎯 Main Objective

The main objective is to answer the following business question:

> **Can geometric measurements be used to automatically detect counterfeit euro banknotes?**

To answer this, the project compares several machine learning approaches and selects the most relevant model for production use.

---

## 📘 Notebook Content

### `ONCFM_detection_faux_billets.ipynb`

This notebook contains the full analytical workflow.

It covers:

• project framing and business objective  
• data import and structure analysis  
• missing value analysis  
• reconstruction of missing `margin_low` values with linear regression  
• target variable distribution  
• geometric variable selection  
• exploratory data analysis  
• outlier detection  
• preprocessing pipeline creation  
• train / test split  
• model evaluation functions  
• logistic regression  
• K-nearest neighbors  
• random forest  
• K-means clustering  
• confusion matrix analysis  
• false positive and false negative interpretation  
• prediction probability analysis  
• final model selection  
• final training on the full known dataset  
• model export with `joblib`  
• prediction on `billets_production.csv`  
• validation of the external prediction script

---

## 🧩 Missing Value Handling

The only missing values in the training dataset concern the `margin_low` feature.

Instead of removing the incomplete rows or replacing the values with a simple average, the missing `margin_low` values are reconstructed using a **linear regression model** trained on the complete rows.

The linear regression uses the other available geometric measurements:

• `diagonal`  
• `height_left`  
• `height_right`  
• `margin_up`  
• `length`

This choice keeps all 1,500 known banknotes in the dataset while producing a complete analysis-ready table for the exploratory analysis and model training steps.

A simple imputer may still be kept inside some preprocessing pipelines as a technical safeguard for future input files, but the main missing value treatment in the notebook is the linear regression reconstruction of `margin_low`.

---

## 🧪 Models Tested

The ONCFM requested four algorithms to be tested:

### Logistic Regression

A supervised classification model used as a simple, interpretable baseline.

### K-nearest Neighbors

A supervised model based on similarity between banknotes.

### Random Forest

A supervised ensemble model used to capture non-linear relationships between measurements and evaluate feature importance.

### K-means

An unsupervised clustering algorithm used to identify natural groups of banknotes and compare them with the known genuine / counterfeit labels.

### Linear Regression

Linear regression is not used as the final counterfeit detection model. It is used upstream to reconstruct the missing `margin_low` values before the classification models are trained.

---

## 🏆 Final Model

The final model selected for production is a **Random Forest classifier** integrated into a preprocessing pipeline.

This model was chosen because it provided strong predictive performance, a very high ROC AUC, robust classification results on the test set, and a useful interpretation of feature importance.

The final workflow includes:

• prior reconstruction of missing `margin_low` values with linear regression  
• preprocessing pipeline for model execution  
• final classification model  
• saved feature list  
• target label mapping

The model is saved as:

```text
modele_detection_faux_billets.joblib
```

---

## 🧾 Prediction Script

The project includes a standalone Python script:

```text
application_detection_billets.py
```

This script can be used in two ways.

### 1. Prediction from a CSV file

```bash
python application_detection_billets.py --csv data/billets_production.csv --output data/outputs/predictions_billets_production_script.csv
```

This command:

• loads the trained model  
• reads the production CSV file  
• predicts whether each banknote is genuine or counterfeit  
• adds prediction labels and probabilities  
• exports a new CSV file with the results

### 2. Prediction from direct geometric values

```bash
python application_detection_billets.py --diagonal 171.76 --height_left 104.01 --height_right 103.54 --margin_low 5.21 --margin_up 3.30 --length 111.42
```

This command returns the predicted class for a single banknote.

---

## 📊 Output Columns

The prediction output includes the original banknote measurements plus:

| Column                    | Description                                            |
| ------------------------- | ------------------------------------------------------ |
| `prediction_binaire`      | Binary prediction returned by the model                |
| `prediction_libelle`      | Human-readable label: `vrai_billet` or `faux_billet`   |
| `probabilite_faux_billet` | Estimated probability that the banknote is counterfeit |

---

## 🧠 Analytical Workflow

The project follows a complete machine learning workflow:

• Import source files  
• Understand the business context  
• Audit data quality  
• Explore the target variable  
• Identify missing values  
• Reconstruct missing `margin_low` values with linear regression  
• Study geometric measurements on the completed dataset  
• Compare genuine and counterfeit banknotes  
• Prepare the machine learning dataset  
• Split data into training and test sets  
• Build preprocessing pipelines  
• Train several models  
• Evaluate models with classification metrics  
• Analyze confusion matrices  
• Compare false positives and false negatives  
• Select the final model  
• Train the final model on all known banknotes  
• Save the model  
• Predict new production banknotes  
• Validate the external application script

---

## 🧰 Technical Stack

| Category         | Tools                     |
| ---------------- | ------------------------- |
| Language         | Python                    |
| Data Analysis    | pandas, numpy             |
| Visualization    | matplotlib, seaborn       |
| Machine Learning | scikit-learn              |
| Model Export     | joblib                    |
| Environment      | Jupyter Notebook, VS Code |
| Script Execution | argparse, subprocess      |

---

## ⚙️ Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:



```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib ipykernel
```

---

## ▶️ How to Run the Notebook

Open the project in VS Code, select the `.venv` Python kernel, then run:

```text
ONCFM_detection_faux_billets.ipynb
```

The notebook expects the following files to be present:

```text
data/billets.csv
data/billets_production.csv
```

Generated production prediction files are stored in:

```text
data/outputs/
```

External test prediction files are stored separately in:

```text
data/tests/outputs/
```

---

## ▶️ How to Run the Application Script

Run prediction on the production file:

```bash
python application_detection_billets.py --csv data/billets_production.csv --output data/outputs/predictions_billets_production_script.csv
```

Run prediction on a custom test file:

```bash
python application_detection_billets.py --csv data/tests/inputs/test_billets_a_predire_sans_reponse.csv --output data/tests/outputs/predictions_test_billets_a_predire_sans_reponse.csv
```

Custom files used for quick tests should be placed in:

```text
data/tests/inputs/
```

Their prediction outputs should be exported to:

```text
data/tests/outputs/
```

Run prediction on one banknote manually:

```bash
python application_detection_billets.py --diagonal 171.76 --height_left 104.01 --height_right 103.54 --margin_low 5.21 --margin_up 3.30 --length 111.42
```

---

## 📦 Final Deliverables

• Machine learning notebook  
• Trained model exported as a `.joblib` file  
• Standalone prediction script  
• Prediction CSV files  
• Production file prediction results  
• Methodological explanation of missing value reconstruction  
• Methodological explanation of model selection  
• Analysis of false positives and false negatives  
• Final support presentation

---

## ⚠️ Limitations

This project is based only on geometric measurements.

The model does not use:

• visual texture analysis  
• image recognition  
• ink analysis  
• paper quality indicators  
• serial number checks  
• security feature detection

The missing `margin_low` values are estimated from other geometric measurements. This avoids removing observations, but the reconstructed values remain model-based estimates and should be interpreted as such.

The results should therefore be interpreted as a machine learning solution based on the available structured data.

Before a real-world deployment, the model should be validated on larger and more recent production datasets.

---

## 📣 Business Value

This project provides the ONCFM with a first operational prototype for counterfeit banknote detection.

It helps transform geometric measurements into a clear classification result:

• genuine banknote  
• counterfeit banknote  
• probability of counterfeit classification

The script can be reused by technical teams to process production CSV files or test individual banknotes manually.

---

## ✅ Project Status

The project includes:

• completed data exploration  
• completed missing value reconstruction with linear regression  
• completed model comparison  
• final model selected  
• final model saved  
• production CSV prediction completed  
• standalone script tested successfully  
• custom test CSV workflow validated successfully  
• dedicated test input/output folders available for exam-style files

The current version is ready to be used as a complete analytical and technical deliverable.