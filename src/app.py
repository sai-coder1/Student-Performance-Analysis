import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import joblib

X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv")["Exam_Score"]
df = pd.read_csv("data/dataset.csv")
model = joblib.load("student_score_model.joblib")

st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"],
[data-testid="stSidebar"], .stMarkdown, label, input, button {
    font-family: 'Inter', sans-serif !important;
}

.stApp, [data-testid="stAppViewContainer"] {
    background-color: #0B1020;
    color: #E2E8F0;
}

[data-testid="stHeader"], .stAppHeader {
    background-color: #0B1020 !important;
}

[data-testid="stToolbar"] {
    background-color: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #11182B;
    border-right: 1px solid #293452;
}

h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700;
    letter-spacing: -0.3px;
}

h1 {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.8px;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #94A3B8 !important;
}

div[data-testid="stMetric"] {
    background-color: #171F35;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #293452;
}

div[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
    font-size: 0.9rem;
    font-weight: 500;
}

div[data-testid="stMetricValue"] {
    color: #A78BFA !important;
    font-weight: 700;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #7C3AED;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.5rem 1rem;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #6D28D9;
    color: white;
    border: none;
}

[data-testid="stPlotlyChart"] {
    border-radius: 12px;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def calculate_permutation_importance(_model, X_test, y_test):

    perm_result = permutation_importance(
        _model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    permutation_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance": perm_result.importances_mean,
            "Std": perm_result.importances_std,
        }
    )

    return permutation_df.sort_values(by="Importance", ascending=False)


st.sidebar.title("🎓 Student Analytics")

st.sidebar.caption("STUDENT PERFORMANCE SYSTEM")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Data Overview",
        "Performance Analysis",
        "Predictions",
        "Model Insights",
    ],
    format_func=lambda x: {
        "Dashboard": "🏠  Dashboard",
        "Data Overview": "📊  Data Overview",
        "Performance Analysis": "📈  Performance Analysis",
        "Predictions": "🎯  Predictions",
        "Model Insights": "🧠  Model Insights",
    }[x],
)

st.sidebar.divider()

st.sidebar.caption("Machine Learning Project")
st.sidebar.caption("Built with Python & Streamlit")

if page == "Dashboard":

    st.title("Student Performance Overview")

    st.write(
        "Explore academic performance, student statistics " "and learning patterns."
    )

    st.divider()

    # Key Performance Indicators
    st.subheader("Key Statistics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", f"{len(df):,}")

    col2.metric("Average Exam Score", f"{df['Exam_Score'].mean():.2f}")

    col3.metric("Average Attendance", f"{df['Attendance'].mean():.2f}%")

    col4.metric("Average Study Hours", f"{df['Hours_Studied'].mean():.2f}")

    st.divider()

    # Main charts
    st.subheader("Student Performance Trends")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Exam Score Distribution**")

        fig, ax = plt.subplots(figsize=(8, 5))

        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        for spine in ax.spines.values():
            spine.set_color("#293452")

        ax.grid(axis="y", color="#293452", alpha=0.5)
        ax.set_axisbelow(True)

        ax.hist(df["Exam_Score"], bins=20, color="#8ECAE6", edgecolor="#0B1020")

        ax.set_xlabel("Exam Score", color="white")
        ax.set_ylabel("Number of Students", color="white")
        ax.tick_params(colors="white")

        st.pyplot(fig)

    with col2:

        st.markdown("**Attendance vs Exam Score**")

        fig, ax = plt.subplots(figsize=(8, 5))

        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        for spine in ax.spines.values():
            spine.set_color("#293452")

        ax.grid(axis="y", color="#293452", alpha=0.5)
        ax.set_axisbelow(True)
        ax.scatter(df["Attendance"], df["Exam_Score"], color="#A78BFA", alpha=0.5)

        ax.set_xlabel("Attendance (%)", color="white")
        ax.set_ylabel("Exam Score", color="white")
        ax.tick_params(colors="white")

        st.pyplot(fig)


elif page == "Data Overview":

    st.title("Dataset Overview")
    st.write(
        "Explore the structure, size and quality of the student " "performance dataset."
    )

    st.divider()

    st.subheader("Dataset Summary")

    total_rows, total_columns = df.shape
    missing_values = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_rows:,}")
    col2.metric("Total Features", total_columns)
    col3.metric("Missing Values", f"{missing_values:,}")
    col4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    st.divider()

    # Section 2: Dataset Preview
    st.subheader("Dataset Preview")

    st.write(
        "Explore student records and search for specific values " "across the dataset."
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        search_query = st.text_input(
            "Search Dataset",
            placeholder="Search by student details, scores, attendance...",
        )

    with col2:
        rows_to_display = st.selectbox(
            "Rows to display", options=[10, 25, 50, 100], index=1
        )

    # Filter dataset based on search query
    if search_query:
        search_results = df[
            df.astype(str)
            .apply(
                lambda column: column.str.contains(search_query, case=False, na=False)
            )
            .any(axis=1)
        ]
    else:
        search_results = df

    st.caption(
        f"Showing {min(rows_to_display, len(search_results)):,} "
        f"of {len(search_results):,} matching records"
    )

    st.dataframe(
        search_results.head(rows_to_display), use_container_width=True, hide_index=True
    )

    st.divider()

    # Section 3: Column Information
    st.subheader("Column Information")

    st.write(
        "Understand the data types and completeness " "of each feature in the dataset."
    )

    column_info = pd.DataFrame(
        {
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values,
        }
    )

    st.dataframe(column_info, use_container_width=True, hide_index=True)

    st.divider()

    # Section 4: Missing Values Analysis
    st.subheader("Missing Values Analysis")

    st.write(
        "Identify missing data in each column " "to understand dataset completeness."
    )

    missing_df = pd.DataFrame(
        {"Column": df.columns, "Missing Values": df.isnull().sum().values}
    )

    missing_df = missing_df[missing_df["Missing Values"] > 0].sort_values(
        by="Missing Values", ascending=False
    )

    if not missing_df.empty:

        col1, col2 = st.columns(2)

        col1.metric("Columns with Missing Values", len(missing_df))

        col2.metric("Total Missing Values", f"{missing_df['Missing Values'].sum():,}")

        st.markdown("**Missing Values by Column**")

        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")

        ax.barh(missing_df["Column"], missing_df["Missing Values"], color="#A78BFA")

        ax.set_xlabel("Number of Missing Values", color="white")
        ax.tick_params(colors="white")

        for spine in ax.spines.values():
            spine.set_color("#293452")

        ax.grid(axis="x", color="#293452", alpha=0.4)
        ax.set_axisbelow(True)

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(missing_df, use_container_width=True, hide_index=True)

    else:
        st.success("No missing values found in the dataset.")

    st.divider()

    # Section 5: Feature Type Analysis
    st.subheader("Feature Type Analysis")

    st.write(
        "Explore the distribution of numerical and "
        "categorical features in the dataset."
    )

    numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Numerical Features", len(numerical_columns))

        st.markdown("**Numerical Columns**")

        for column in numerical_columns:
            st.write(f"• {column}")

    with col2:
        st.metric("Categorical Features", len(categorical_columns))

        st.markdown("**Categorical Columns**")

        for column in categorical_columns:
            st.write(f"• {column}")


elif page == "Performance Analysis":

    st.title("Student Score Prediction")

    st.write(
        "Predict a student's expected exam score using "
        "academic performance, study habits and personal "
        "background information."
    )

    st.caption(
        "Enter the student's details below to generate "
        "a prediction using the trained Linear Regression model."
    )

    st.divider()

    # SECTION 1: Study Habits & Academic Performance
    st.subheader("Study Habits & Academic Performance")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Study Hours vs Exam Score**")
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        ax.scatter(df["Hours_Studied"], df["Exam_Score"], color="#A78BFA", alpha=0.35)
        ax.set_xlabel("Hours Studied", color="white")
        ax.set_ylabel("Exam Score", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#293452")
        ax.grid(color="#293452", alpha=0.4)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**Attendance vs Exam Score**")
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        ax.scatter(df["Attendance"], df["Exam_Score"], color="#8ECAE6", alpha=0.35)
        ax.set_xlabel("Attendance (%)", color="white")
        ax.set_ylabel("Exam Score", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#293452")
        ax.grid(color="#293452", alpha=0.4)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # SECTION 2: Student Characteristics
    st.subheader("Student Characteristics")
    st.write(
        "Compare average exam scores across motivation and parental involvement levels."
    )

    motivation_scores = (
        df.groupby("Motivation_Level")["Exam_Score"]
        .mean()
        .reindex(["Low", "Medium", "High"])
    )
    parental_scores = (
        df.groupby("Parental_Involvement")["Exam_Score"]
        .mean()
        .reindex(["Low", "Medium", "High"])
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Motivation Level vs Average Exam Score**")
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        ax.bar(
            motivation_scores.index,
            motivation_scores.values,
            color=["#8ECAE6", "#219EBC", "#A78BFA"],
            width=0.6,
        )
        ax.set_xlabel("Motivation Level", color="white")
        ax.set_ylabel("Average Exam Score", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#293452")
        ax.grid(axis="y", color="#293452", alpha=0.4)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("**Parental Involvement vs Average Exam Score**")
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        ax.bar(
            parental_scores.index,
            parental_scores.values,
            color=["#8ECAE6", "#219EBC", "#A78BFA"],
            width=0.6,
        )
        ax.set_xlabel("Parental Involvement", color="white")
        ax.set_ylabel("Average Exam Score", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#293452")
        ax.grid(axis="y", color="#293452", alpha=0.4)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # SECTION 3: Correlation Analysis
    st.subheader("Correlation Analysis")
    st.write(
        "Explore relationships between numerical student features and exam performance."
    )

    numerical_df = df.select_dtypes(include="number")
    correlation_matrix = numerical_df.corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#171F35")
    ax.set_facecolor("#171F35")
    heatmap = ax.imshow(correlation_matrix, cmap="YlGnBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation_matrix.columns)))
    ax.set_yticks(range(len(correlation_matrix.columns)))
    ax.set_xticklabels(
        correlation_matrix.columns, rotation=45, ha="right", color="white"
    )
    ax.set_yticklabels(correlation_matrix.columns, color="white")

    for i in range(len(correlation_matrix.columns)):
        for j in range(len(correlation_matrix.columns)):
            value = correlation_matrix.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black" if abs(value) < 0.5 else "white",
                fontsize=8,
            )

    colorbar = fig.colorbar(heatmap, ax=ax)
    colorbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(colorbar.ax.get_yticklabels(), color="white")
    ax.set_title("Correlation Between Numerical Features", color="white", pad=15)
    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # SECTION 4: Interactive Performance Filters
    st.subheader("Explore Student Groups")
    st.write(
        "Filter students by attendance and motivation to explore their academic performance."
    )

    col1, col2 = st.columns(2)
    with col1:
        attendance_range = st.slider(
            "Select Attendance Range (%)", min_value=0, max_value=100, value=(50, 100)
        )
    with col2:
        motivation_filter = st.multiselect(
            "Select Motivation Levels",
            options=["Low", "Medium", "High"],
            default=["Low", "Medium", "High"],
        )

    filtered_df = df[
        (df["Attendance"] >= attendance_range[0])
        & (df["Attendance"] <= attendance_range[1])
        & (df["Motivation_Level"].isin(motivation_filter))
    ]

    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Filtered Students", f"{len(filtered_df):,}")

    if not filtered_df.empty:
        col2.metric("Average Exam Score", f"{filtered_df['Exam_Score'].mean():.2f}")
        col3.metric("Average Attendance", f"{filtered_df['Attendance'].mean():.2f}%")
        st.markdown("**Filtered Student Performance**")
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#171F35")
        ax.set_facecolor("#171F35")
        ax.hist(
            filtered_df["Exam_Score"], bins=20, color="#A78BFA", edgecolor="#171F35"
        )
        ax.set_xlabel("Exam Score", color="white")
        ax.set_ylabel("Number of Students", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#293452")
        ax.grid(axis="y", color="#293452", alpha=0.4)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning("No students match the selected filters.")

    st.divider()

    # SECTION 5: Key Performance Insights
    st.subheader("Key Performance Insights")
    attendance_corr = df["Attendance"].corr(df["Exam_Score"])
    study_corr = df["Hours_Studied"].corr(df["Exam_Score"])
    highest_motivation = df.groupby("Motivation_Level")["Exam_Score"].mean().idxmax()
    highest_parental = df.groupby("Parental_Involvement")["Exam_Score"].mean().idxmax()

    def show_insight(title, message):
        st.markdown(
            f"""
            <div style="background-color:#171F35; border:1px solid #394665;
                        border-left:4px solid #A78BFA; border-radius:12px;
                        padding:20px; min-height:105px; margin-bottom:14px;
                        box-sizing:border-box;">
                <div style="color:#A78BFA; font-size:16px; font-weight:700;
                            margin-bottom:8px;">{title}</div>
                <div style="color:#F1F5F9; font-size:14px; line-height:1.6;">
                    {message}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        show_insight(
            "Attendance", f"Correlation with exam score is {attendance_corr:.2f}."
        )
        show_insight("Study Hours", f"Correlation with exam score is {study_corr:.2f}.")
    with col2:
        show_insight(
            "Motivation",
            f"The {highest_motivation} motivation group has the highest average exam score.",
        )
        show_insight(
            "Parental Involvement",
            f"The {highest_parental} involvement group has the highest average exam score.",
        )

    st.caption(
        "These insights describe patterns in this dataset. They do not establish cause-and-effect relationships."
    )


elif page == "Predictions":

    st.title("Student Score Prediction")

    st.write(
        "Predict a student's expected exam score using "
        "academic performance, study habits and personal "
        "background information."
    )

    st.caption("Powered by your trained Linear Regression model.")

    st.divider()

    # Prediction Form
    with st.form("prediction_form"):

        # SECTION 1: Academic Performance
        st.subheader("📚 Academic Performance")

        st.write("Enter the student's academic details.")

        col1, col2, col3 = st.columns(3)

        with col1:
            hours_studied = st.number_input(
                "Hours Studied", min_value=0, max_value=50, value=10
            )

        with col2:
            attendance = st.number_input(
                "Attendance (%)", min_value=0, max_value=100, value=80
            )

        with col3:
            previous_scores = st.number_input(
                "Previous Scores", min_value=0, max_value=100, value=70
            )

        col1, col2 = st.columns(2)

        with col1:
            tutoring_sessions = st.number_input(
                "Tutoring Sessions", min_value=0, max_value=10, value=2
            )

        with col2:
            parental_involvement = st.selectbox(
                "Parental Involvement", ["Low", "Medium", "High"]
            )

        st.divider()

        # SECTION 2: Study Habits
        st.subheader("⏰ Study Habits")

        st.write(
            "Provide information about the student's "
            "daily routine and learning habits."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            sleep_hours = st.number_input(
                "Sleep Hours", min_value=0, max_value=24, value=7
            )

        with col2:
            physical_activity = st.number_input(
                "Physical Activity", min_value=0, max_value=10, value=3
            )

        with col3:
            motivation_level = st.selectbox(
                "Motivation Level", ["Low", "Medium", "High"]
            )

        col1, col2 = st.columns(2)

        with col1:
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])

        with col2:
            peer_influence = st.selectbox(
                "Peer Influence", ["Positive", "Neutral", "Negative"]
            )

        st.divider()

        # SECTION 3: Student Background
        st.subheader("👤 Student Background")

        st.write("Enter additional information about the student.")

        col1, col2, col3 = st.columns(3)

        with col1:
            access_resources = st.selectbox(
                "Access to Resources", ["Low", "Medium", "High"]
            )

        with col2:
            internet_access = st.selectbox("Internet Access", ["Yes", "No"])

        with col3:
            family_income = st.selectbox("Family Income", ["Low", "Medium", "High"])

        col1, col2 = st.columns(2)

        with col1:
            teacher_quality = st.selectbox("Teacher Quality", ["Low", "Medium", "High"])

        with col2:
            school_type = st.selectbox("School Type", ["Public", "Private"])

        col1, col2, col3 = st.columns(3)

        with col1:
            learning_disabilities = st.selectbox("Learning Disabilities", ["Yes", "No"])

        with col2:
            parental_education = st.selectbox(
                "Parental Education", ["High School", "College", "Postgraduate"]
            )

        with col3:
            distance_from_home = st.selectbox(
                "Distance from Home", ["Near", "Moderate", "Far"]
            )

        gender = st.selectbox("Gender", ["Male", "Female"])

        st.divider()

        predict_button = st.form_submit_button(
            "Predict Exam Score", use_container_width=True
        )

    # SECTION 4: Prediction
    if predict_button:

        input_data = pd.DataFrame(
            [
                {
                    "Hours_Studied": hours_studied,
                    "Attendance": attendance,
                    "Sleep_Hours": sleep_hours,
                    "Previous_Scores": previous_scores,
                    "Tutoring_Sessions": tutoring_sessions,
                    "Physical_Activity": physical_activity,
                    "Parental_Involvement": parental_involvement,
                    "Access_to_Resources": access_resources,
                    "Extracurricular_Activities": extracurricular,
                    "Motivation_Level": motivation_level,
                    "Internet_Access": internet_access,
                    "Family_Income": family_income,
                    "Teacher_Quality": teacher_quality,
                    "School_Type": school_type,
                    "Peer_Influence": peer_influence,
                    "Learning_Disabilities": learning_disabilities,
                    "Parental_Education_Level": parental_education,
                    "Distance_from_Home": distance_from_home,
                    "Gender": gender,
                }
            ]
        )

        # Create engineered features
        input_data["Study_Category"] = pd.cut(
            input_data["Hours_Studied"],
            bins=[0, 10, 20, 30, 50],
            labels=["Low", "Medium", "High", "Very High"],
            include_lowest=True,
        )

        input_data["Attendance_Category"] = pd.cut(
            input_data["Attendance"],
            bins=[0, 70, 85, 100],
            labels=["Low", "Moderate", "High"],
            include_lowest=True,
        )

        # Generate prediction
        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div style="
                background: #171F35;
                border: 1px solid #A78BFA;
                border-radius: 16px;
                padding: 28px;
                text-align: center;
                margin-top: 15px;
                margin-bottom: 20px;
            ">
                <p style="
                    color: #C4B5FD;
                    font-size: 16px;
                    margin-bottom: 8px;
                ">
                    Predicted Exam Score
                </p>

                <h1 style="
                    color: #A78BFA;
                    font-size: 48px;
                    margin: 0;
                ">
                    {prediction:.2f}
                </h1>

                <p style="
                    color: #CBD5E1;
                    font-size: 14px;
                    margin-top: 10px;
                ">
                    Estimated score from the trained model
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Input Summary
        st.subheader("Student Input Summary")

        st.dataframe(input_data, use_container_width=True, hide_index=True)

        st.caption("This is a model-based estimate, not a guaranteed " "exam result.")

elif page == "Model Insights":
    st.title("Model Insights")
    st.write("Explore model performance and feature importance.")
    st.subheader("Model Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "0.4549")
    col2.metric("RMSE", "1.8053")
    col3.metric("R² Score", "0.7694")

    st.subheader("Feature Coefficients")
    coefficients = model.named_steps["model"].coef_

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    coefficient_df = pd.DataFrame(
        {"Feature": feature_names, "Coefficient": coefficients}
    )

    coefficient_df["Absolute Coefficient"] = coefficient_df["Coefficient"].abs()

    coefficient_df = coefficient_df.sort_values(
        by="Absolute Coefficient", ascending=False
    )
    st.dataframe(coefficient_df.head(15))

    st.subheader("Top 15 Feature Coefficients")

    top_features = coefficient_df.head(15).sort_values(by="Coefficient")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(top_features["Feature"], top_features["Coefficient"])

    ax.axvline(x=0, color="black", linestyle="--")

    ax.set_xlabel("Coefficient Value")
    ax.set_ylabel("Feature")
    ax.set_title("Linear Regression Feature Coefficients")

    st.pyplot(fig)

    st.subheader("Permutation Feature Importance")

    permutation_df = calculate_permutation_importance(model, X_test, y_test)

    st.dataframe(permutation_df.head(15))
