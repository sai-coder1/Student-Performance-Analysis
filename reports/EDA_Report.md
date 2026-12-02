# Student Performance Analysis & Prediction System

# Exploratory Data Analysis (EDA) Report

## 1. Project Overview

### Project Title
Student Performance Analysis & Prediction System

### Project Description
This project aims to analyse student performance using academic, personal, and environmental factors. It explores how these factors relate to students' examination scores and uses machine learning techniques to predict student performance.

### Objective
- Explore the dataset and understand its structure.
- Identify patterns and relationships between student-related factors and exam scores.
- Detect missing values, duplicates, and potential outliers.
- Identify important features that may help predict examination performance.
- Prepare the dataset for machine learning.

### Purpose of EDA
Exploratory Data Analysis is performed to understand the dataset, discover meaningful patterns, identify data quality issues, and make informed decisions before building machine learning models.

### Target Variable
`Exam_Score` – The examination score that the machine learning model aims to predict.

## 2. Dataset Overview

The dataset consists of 6,607 records and 20 columns related to student performance and influencing factors.

- Numerical features: 7
- Categorical features: 13
- Target variable: `Exam_Score`
- Memory usage: Approximately 1 MB

The dataset contains academic, personal, and environmental factors that can be explored to understand their relationship with student exam performance.

## 3. Data Quality Analysis

### Missing Values
- Total missing values: 235
- Columns affected: 3
- Rows affected: 229

### Missing Value Distribution
- `Teacher_Quality`: 78
- `Parental_Education_Level`: 90
- `Distance_from_Home`: 67

### Duplicate Records
- Duplicate rows: 0

### Missing Value Treatment
The missing values in the three categorical columns were handled using mode imputation, replacing each missing value with the most frequently occurring category in its respective column.

### Conclusion
The original dataset contained 235 missing values but no duplicate records. Missing values were identified for treatment before model development.
## 4. Numerical Data Analysis

### Statistical Summaries
- The dataset contains 7 numerical features.
- The average study time is approximately 20 hours.
- Average attendance is approximately 80%.
- Average sleep duration is approximately 7 hours.
- The average previous examination score is approximately 75.
- The average `Exam_Score` is 67.24, with a median of 67.

### Outlier Analysis

The Interquartile Range (IQR) method was used to identify potential outliers in numerical features.

### Features with potential outliers:
- `Hours_Studied`: Values below 4 or above 36.
- `Tutoring_Sessions`: Values above 3.5.
- `Exam_Score`: Values below 59 or above 75.

### Outlier Count Analysis:

| Feature | Potential Outliers |
|---|---:|
| `Hours_Studied` | 43 |
| `Tutoring_Sessions` | 430 |
| `Exam_Score` | 104 |

No potential outliers were identified in `Attendance`, `Sleep_Hours`, `Previous_Scores`, or `Physical_Activity`.

**Observations:**
- `Tutoring_Sessions` contains the highest number of potential outliers (430).
- `Exam_Score` has 104 potential outliers, including 28 low outliers and 76 high outliers.
- `Hours_Studied` contains 43 potential outliers.
- These values require investigation before making data-cleaning decisions.

### Exam Score Outlier Investigation

One record was found with an `Exam_Score` of 101, exceeding the commonly expected 100-point maximum.

- The score requires verification against the dataset's scoring rules.
- Other flagged scores may represent valid student performance and should not automatically be treated as errors.
- No outlier removal or modification was performed during this analysis.

**Important Observation:**
- Attendance and study hours show meaningful variation among students.
- `Exam_Score` has a relatively small standard deviation of approximately 3.89.
- Further analysis is required to understand relationships between numerical features and exam performance.

## 5. Categorical Data Analysis


### Motivation Level Distribution

The dataset contains three motivation categories:

- Medium: 3,351 students
- Low: 1,937 students
- High: 1,319 students

**Observation:** Most students belong to the Medium motivation category, while High motivation has the lowest representation.

### Parental Involvement Distribution

The dataset contains three parental involvement categories:

- Medium: 3,362 students
- High: 1,908 students
- Low: 1,337 students

**Observation:** Most students belong to the Medium parental involvement category, while Low parental involvement has the lowest representation.

### Access to Resources Distribution

The dataset contains three categories of access to resources:

- Medium: 3,319 students
- High: 1,975 students
- Low: 1,313 students

**Observation:** Most students have Medium access to resources, while Low access has the lowest representation.

### Extracurricular Activities Distribution

- Yes: 3,938 students
- No: 2,669 students

**Observation:** Most students participate in extracurricular activities, while a smaller proportion do not.

### Family Income Distribution

- Low: 2,672 students
- Medium: 2,666 students
- High: 1,269 students

**Observation:** Low and Medium family income categories have nearly equal representation, while the High income category has the fewest students.

### Teacher Quality Distribution

- Medium: 4,003 students
- High: 1,947 students
- Low: 657 students

**Observation:** Most students fall under the Medium teacher-quality category, while the Low category has the fewest students.

### School Type Distribution

- Public: 4,598 students
- Private: 2,009 students

**Observation:** The dataset contains more students from public schools than private schools.

### Peer Influence Distribution

- Positive: 2,638 students
- Neutral: 2,592 students
- Negative: 1,377 students

**Observation:** Positive and Neutral peer influence categories have nearly equal representation, while Negative has the lowest representation.

### Learning Disabilities Distribution

- No: 5,912 students
- Yes: 695 students

**Observation:** Most students are recorded as having no learning disabilities, while a smaller proportion are recorded as having learning disabilities.

### Parental Education Level Distribution

- High School: 3,313 students
- College: 1,989 students
- Postgraduate: 1,305 students

**Observation:** Most students have parents whose highest recorded education level is High School, while Postgraduate has the lowest representation.

### Distance from Home Distribution

- Near: 3,951 students
- Moderate: 1,998 students
- Far: 658 students

**Observation:** Most students live Near their school, while the Far category has the lowest representation.

### Gender Distribution

- Male: 3,814 students
- Female: 2,793 students

**Observation:** The dataset contains more male students than female students, although both categories are represented.

### Internet Access Distribution

- Yes: 6,108 students
- No: 499 students

**Observation:** Most students have internet access, while a relatively small number of students do not.


### Group-wise Exam Score Comparisons

Average examination scores were calculated for each category of all 13 categorical features using `groupby()`.

| Feature | Highest average score category | Lowest average score category |
|---|---|---|
| Parental Involvement | High (68.09) | Low (66.36) |
| Access to Resources | High (68.09) | Low (66.20) |
| Extracurricular Activities | Yes (67.44) | No (66.93) |
| Motivation Level | High (67.70) | Low (66.75) |
| Internet Access | Yes (67.29) | No (66.54) |
| Family Income | High (67.84) | Low (66.85) |
| Teacher Quality | High (67.68) | Low (66.75) |
| School Type | Private (67.29) | Public (67.21) |
| Peer Influence | Positive (67.62) | Negative (66.56) |
| Learning Disabilities | No (67.35) | Yes (66.27) |
| Parental Education | Postgraduate (67.97) | High School (66.90) |
| Distance from Home | Near (67.49) | Far (66.46) |
| Gender | Female (67.24) | Male (67.23) |

**Important Observations:**
- Access to Resources shows the largest difference between category averages (1.89 marks).
- Parental Involvement also shows a noticeable difference (1.73 marks).
- Gender and School Type show very small differences in average exam scores.
- These comparisons indicate associations and do not establish causation.

### Key Findings and Interpretation

- Medium is the most common category for Parental Involvement, Access to Resources, and Motivation Level.
- Most students have internet access and participate in extracurricular activities.
- Access to Resources shows the largest difference in average examination scores (1.89 marks) between its highest and lowest categories.
- Parental Involvement also shows a noticeable difference (1.73 marks).
- Students with postgraduate-educated parents have the highest average score in the Parental Education categories.
- Positive peer influence and shorter distance from home are associated with higher average examination scores.
- Gender and School Type show almost no difference in average examination scores.
- These findings indicate associations between categorical features and exam scores; they do not establish cause-and-effect relationships.


## 6. Correlation Analysis

### Strongest Positive Correlations
- `Attendance` and `Exam_Score`: 0.58
- `Hours_Studied` and `Exam_Score`: 0.45

### Weak Correlations
- `Previous_Scores` and `Exam_Score`: 0.18
- `Tutoring_Sessions` and `Exam_Score`: 0.16
- `Physical_Activity` and `Exam_Score`: 0.03
- `Sleep_Hours` and `Exam_Score`: -0.02

### Important Observations
- Attendance has the strongest positive correlation with examination scores.
- Study hours also show a moderate positive relationship with examination scores.
- Most other numerical features have weak or almost no linear correlation with `Exam_Score`.
- Most numerical features have very weak correlations with one another.
- Correlation indicates association and does not establish causation.


## 7. Data Visualisations

### 7.1 Exam Score Distribution

The histogram shows the distribution of students' examination scores. It helps identify the range in which most scores are concentrated.

![Distribution of Exam Scores](images/exam_score_distribution.png)

**Observation:** The average exam score is approximately 67.24, and the median is 67.

- Box plots:

### 7.2 Attendance vs Exam Score

The scatter plot with a regression line illustrates the relationship between student attendance and examination scores.

![Attendance vs Exam Score](images/attendance_vs_exam_score.png)

**Observation:**
- A positive relationship can be observed between attendance and examination scores.
- Students with higher attendance generally tend to achieve higher scores.
- However, students with the same attendance can have different examination scores.
- Attendance alone does not determine a student's examination performance.

### 7.3 Correlation Heatmap

The correlation heatmap represents the correlation coefficients between numerical features using different colour intensities.

![Correlation Heatmap](images/correlation_heatmap.png)

**Observation:**
- Attendance has the strongest positive correlation with `Exam_Score` (0.58).
- `Hours_Studied` also shows a moderate positive correlation (0.45).
- Most other numerical features have weak correlations with examination scores.
- The heatmap helps identify numerical features that may be useful for machine learning.


### 7.4 Exam Score Distribution by Motivation Level

The boxplot compares the distribution of examination scores among students with different motivation levels (Low, Medium, and High).

![Exam Score by Motivation Level](images/motivation_vs_exam_score.png)

**Observation:**
- The median examination scores are relatively close across all three motivation categories.
- The Medium motivation category shows a slightly higher median score.
- The Low motivation category has a wider spread of scores.
- The distributions show that students with the same motivation level can achieve different examination scores.
- Motivation level alone does not determine examination performance.


## 8. Key Findings

The following key findings were identified during Exploratory Data Analysis:

1. **Attendance:** Attendance has the strongest positive correlation with examination scores (0.58).
2. **Study Hours:** Hours studied shows a moderate positive correlation with examination scores (0.45).
3. **Previous Scores:** Previous examination scores have a weak positive correlation (0.18) with the target variable.
4. **Categorical Features:** Access to Resources and Parental Involvement show noticeable differences in average examination scores across their categories.
5. **Motivation Level:** Students in the High motivation category have a higher average examination score than those in the Low motivation category.
6. **Data Quality:** The original dataset contained 235 missing values across three categorical columns and no duplicate records.
7. **Outliers:** Potential outliers were identified in Hours_Studied, Tutoring_Sessions, and Exam_Score. These require careful investigation before removal.
8. **Target Variable:** The average examination score is approximately 67.24, with a median of 67.

**Overall Finding:** Attendance and study hours show the strongest relationships with examination scores among the numerical features. Both numerical and categorical features may provide useful information for predicting student performance.

## 9. Conclusion

Exploratory Data Analysis helped us understand the Student Performance dataset, identify data quality issues, and discover relationships between different student-related factors and examination scores.

The analysis showed that Attendance and Hours_Studied have the strongest positive correlations with Exam_Score among the numerical features. Categorical features such as Access_to_Resources and Parental_Involvement also showed differences in average examination scores.

Missing values were identified and handled, and potential outliers were investigated. The visualisations provided a better understanding of the dataset and its patterns.

Overall, the EDA process provided useful insights and a foundation for the next stage of the project: data preprocessing, feature engineering, and machine learning model development.