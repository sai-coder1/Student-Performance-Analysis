# 🎓 Student Performance Analysis & Prediction System

**An end-to-end Machine Learning project that transforms student data into meaningful academic insights and exam score predictions.**

Built using Python, Pandas, Scikit-learn and Streamlit.

## 📌 Overview

This project analyzes **6,607 student records** to explore factors associated with academic performance and predict exam scores using machine learning regression models.

It covers the complete ML workflow, from exploratory data analysis and feature engineering to model evaluation and an interactive prediction dashboard.

## ✨ Key Features

- Exploratory Data Analysis and statistical visualizations.
- Missing-value analysis and data preprocessing.
- Feature engineering using study hours and attendance.
- Linear Regression and Random Forest model development.
- Hyperparameter tuning and model comparison.
- Model evaluation using MAE, MSE, RMSE and R².
- Interactive Streamlit dashboard.
- Student exam score prediction.
- Model coefficients and permutation importance analysis.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| Dashboard | Streamlit |
| Tools | Jupyter Notebook, Git, GitHub |

## 📊 Model Performance

Models were evaluated on the same held-out test dataset.

| Metric | Linear Regression | Random Forest | Tuned Random Forest |
|---|---:|---:|---:|
| MAE ↓ | **0.4549** | 1.0792 | 1.0451 |
| RMSE ↓ | **1.8053** | 2.1503 | 2.0940 |
| R² ↑ | **0.7694** | 0.6729 | 0.6898 |

**Selected Model: Linear Regression**

Linear Regression achieved the best results across all evaluated test metrics and was selected for the final prediction pipeline.

## ⚙️ Machine Learning Workflow

1. **Data Exploration:** Analyzed numerical and categorical features, distributions, correlations and missing values.
2. **Feature Engineering:** Created `Study_Category` and `Attendance_Category`.
3. **Preprocessing:** Applied median imputation, standard scaling, categorical imputation and one-hot encoding.
4. **Model Training:** Developed Linear Regression and Random Forest regression models.
5. **Evaluation:** Compared models using regression metrics and cross-validation.
6. **Prediction:** Integrated the saved preprocessing and prediction pipeline into Streamlit.

Preprocessing was fitted on training data only to prevent data leakage.

## 🏗️ ML Architecture

The following diagram illustrates the project's workflow:

```mermaid
flowchart TD
    A["Student Dataset"] --> B["Exploratory Data Analysis"]
    B --> C["Data Cleaning & Feature Engineering"]
    C --> D["Train-Test Split"]
    D --> E["Preprocessing Pipeline"]
    E --> F["Model Training"]
    F --> G["Model Evaluation & Comparison"]
    G --> H["Selected Linear Regression Pipeline"]
    H --> I["Save Model using Joblib"]
    I --> J["Streamlit Dashboard"]
    J --> K["Student Input"]
    K --> L["Predicted Exam Score"]
```

## 🖥️ Dashboard Preview

The Streamlit application provides five interactive sections:

- **Dashboard:** Student performance summary and visualizations.
- **Data Overview:** Dataset structure, feature information and missing values.
- **Performance Analysis:** Relationships, correlations and interactive filters.
- **Predictions:** Estimated exam scores based on student information.
- **Model Insights:** Evaluation metrics, coefficients and permutation importance.

### 1. Dashboard Overview

![Dashboard Overview](<img width="1815" height="864" alt="image" src="https://github.com/user-attachments/assets/23f7561e-baa9-4984-90e3-cbe0fe470b19" />
)

### 2. Performance Analysis

![Performance Analysis](<img width="1811" height="808" alt="image" src="https://github.com/user-attachments/assets/587abe56-63d0-4a0e-b83a-4c32b5ad643d" />
)

### 3. Student Score Prediction

![Prediction Dashboard](<img width="1803" height="818" alt="image" src="https://github.com/user-attachments/assets/9bc7d515-5b82-466e-b7f1-b22c0f90bfc9" />
)

## 🚀 Live Demo

**Live Application:** Coming soon — deployment pending.

<!-- After deploying, replace the line above with:
[Open Live Dashboard](YOUR_STREAMLIT_APP_URL)
-->

## 💻 Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/sai-coder1/Student-Performance-Analysis.git
cd Student-Performance-Analysis
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python -m streamlit run app.py
```

## 📁 Project Structure

```text
Student-Performance-Analysis/
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── exploration.ipynb
│
├── reports/
│   ├── EDA_Report.md
│   └── images/
│
├── app.py
├── student_score_model.joblib
├── X_test.csv
├── y_test.csv
├── requirements.txt
└── README.md
```

## 🔮 Future Improvements

- Experiment with advanced regression algorithms.
- Improve model generalization.
- Explore SHAP for model explainability.
- Deploy the dashboard online.

## 👩‍💻 Author

**Sai**  
B.Tech — Computer Science and Engineering

[GitHub Profile](https://github.com/sai-coder1) · [Project Repository](https://github.com/sai-coder1/Student-Performance-Analysis)

---

*Built as a hands-on project in Data Analytics, Machine Learning and Python application development.*
