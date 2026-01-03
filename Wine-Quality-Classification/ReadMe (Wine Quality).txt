# Wine Quality Classification (Machine Learning)

This project focuses on predicting **wine quality** using supervised machine learning techniques.
The task is formulated as a **binary classification problem**, where wines are classified as:

- **Good quality (1)** → quality ≥ 7  
- **Not good quality (0)** → quality < 7  

Two models are implemented and compared:
- Logistic Regression
- Random Forest Classifier

---

## Dataset
- Source: UCI Machine Learning Repository  
- Dataset: Wine Quality – Red Wine  
- Link: https://archive.ics.uci.edu/ml/datasets/Wine+Quality  

The dataset contains physicochemical properties of red wine such as acidity, alcohol, sulphates, pH, etc.

---

## Project Structure

 wine-quality-classification/
├── README.md
├── requirements.txt
├── notebooks/
│ └── Task1_Wine_Quality_Classification.ipynb
├── src/
│ └── train_and_evaluate.py
├── figures/
├── results/


---

## Exploratory Data Analysis (EDA)
- Checked missing values and data types
- Visualized feature distributions
- Correlation heatmap to identify relationships between variables
- Analyzed target class imbalance

---

## Data Preprocessing
- Binary target creation (quality ≥ 7)
- Stratified train-test split
- PowerTransformer (Yeo–Johnson) to handle skewness
- StandardScaler for feature scaling
- Class imbalance handled using `class_weight='balanced'`

---

## Models Used

### 1. Logistic Regression
- Pipeline with transformation and scaling
- Hyperparameter tuning using GridSearchCV
- Evaluated using F1-score and ROC-AUC

### 2. Random Forest Classifier
- Tree-based ensemble model
- Hyperparameter tuning using GridSearchCV
- Feature importance analysis performed

---

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

---

## Results Summary
Random Forest achieved better overall performance compared to Logistic Regression, particularly in:
- Higher F1-score
- Better ROC-AUC
- Improved recall for the minority class

---

## How to Run

### Install dependencies
```bash
pip install -r requirements.txt
