# ==========================================
# IMPORTS
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import joblib
import ast

from streamlit_option_menu import option_menu
from scipy.stats import ttest_ind, chi2_contingency
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="MovieIQ – Movie Success Analytics & Prediction Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("movie_cleaned.csv")


def extract_genre(x):
    try:
        data = ast.literal_eval(x)

        if len(data) > 0:
            return data[0]["name"]

        return "Unknown"

    except:
        return "Unknown"


df["genre"] = df["genres"].apply(extract_genre)

df["success"] = (
    df["revenue"] > df["budget"]
).astype(int)

model = joblib.load("model.pkl")

X_test = joblib.load("X_test.pkl")

y_test = joblib.load("y_test.pkl")

st.sidebar.title("Filters")

# ==========================================
# CALCULATE MODEL METRICS
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

# SIDEBAR

genre = st.sidebar.selectbox(
    "Genre",
    ["All"] + sorted(df["genre"].unique())
)

rating = st.sidebar.slider(
    "Minimum Rating",
    float(df.vote_average.min()),
    float(df.vote_average.max()),
    float(df.vote_average.min())
)

filtered_df = df.copy()

if genre != "All":
    filtered_df = filtered_df[
        filtered_df["genre"] == genre
    ]

filtered_df = filtered_df[
    filtered_df["vote_average"] >= rating
]

selected = option_menu(
    menu_title=None,
    options=[
        "Home",
        "Dashboard",
        "Statistics",
        "Model",
        "Predict",
        "Insights"
    ],
    icons=[
        "house",
        "bar-chart",
        "clipboard-data",
        "cpu",
        "magic",
        "lightbulb"
    ],
    orientation="horizontal"
)


def home_page():

    st.title("🎬 MovieIQ — Movie Success Analytics & Prediction")

    st.markdown(
        """
        ### Movie Success Analysis using Machine Learning

        Welcome to **MovieIQ**, an interactive analytics dashboard designed to
        analyse movie performance, discover business insights and predict whether
        a movie is likely to become commercially successful.
        """
    )

    st.divider()

    # -----------------------
    # KPI CARDS
    # -----------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "🎬 Total Movies",
        f"{len(df):,}"
    )

    c2.metric(
        "⭐ Average Rating",
        f"{df['vote_average'].mean():.2f}"
    )

    c3.metric(
        "💰 Average Revenue",
        f"${df['revenue'].mean()/1_000_000:.2f} M"
    )

    c4.metric(
        "✅ Success Rate",
        f"{df['success'].mean()*100:.1f}%"
    )

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        st.subheader("📌 Business Problem")

        st.write(
            """
Movie production requires substantial financial investment,
yet many films fail to recover their production costs.

Studios need data-driven insights to understand which factors
influence commercial success and reduce investment risk.

MovieIQ analyses historical movie data and applies Machine
Learning to predict whether a movie is likely to become
successful.
        """
        )

        st.subheader("🎯 Project Objectives")

        st.markdown("""
- Analyse movie performance

- Explore trends and relationships

- Perform statistical analysis

- Build an interactive dashboard

- Predict movie success using Machine Learning

- Provide business recommendations
""")

    with right:

        st.subheader("🛠 Technology Stack")

        st.info("""
Python

Pandas

NumPy

Plotly

Scikit-Learn

SciPy

Streamlit

Joblib
""")

    st.divider()

    st.subheader("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Genres",
        df["genre"].nunique()
    )

    col2.metric(
        "Highest Rating",
        f"{df['vote_average'].max():.1f}"
    )

    col3.metric(
        "Highest Revenue",
        f"${df['revenue'].max()/1_000_000:.1f} M"
    )

    st.divider()

    st.info(
        """
### 📚 How to Use

Use the navigation bar above to explore different sections of the project.

- 🏠 Home → Project overview
- 📊 Dashboard → Interactive visualisations
- 📈 Statistics → Statistical hypothesis testing
- 🤖 Model → Machine Learning performance
- 🎯 Predict → Predict movie success
- 💡 Insights → Business recommendations
"""
    )


def dashboard_page():

    st.title("📊 Movie Analytics Dashboard")

    st.caption("Interactive dashboard for analysing movie performance")

    st.divider()

    # -------------------------
    # KPI CARDS
    # -------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "🎬 Total Movies",
        f"{len(filtered_df):,}"
    )

    c2.metric(
        "⭐ Average Rating",
        f"{filtered_df['vote_average'].mean():.2f}"
    )

    c3.metric(
        "💰 Average Revenue",
        f"${filtered_df['revenue'].mean()/1_000_000:.2f} M"
    )

    c4.metric(
        "✅ Success Rate",
        f"{filtered_df['success'].mean()*100:.1f}%"
    )

    st.divider()

    # ==========================================
    # CHART ROW 1
    # ==========================================

    left, right = st.columns(2)

    # -----------------------------
    # Budget vs Revenue
    # -----------------------------
    with left:

        fig_budget = px.scatter(
            filtered_df,
            x="budget",
            y="revenue",
            color="success",
            hover_name="title",
            title="Budget vs Revenue",
            labels={
                "budget": "Budget",
                "revenue": "Revenue"
            }
        )

        fig_budget.update_layout(
            height=450
        )

        st.plotly_chart(
            fig_budget,
            use_container_width=True
        )

    # -----------------------------
    # Genre Distribution
    # -----------------------------
    with right:

        genre_count = (
            filtered_df["genre"]
            .value_counts()
            .reset_index()
        )

        genre_count.columns = [
            "Genre",
            "Movies"
        ]

        fig_genre = px.bar(
            genre_count,
            x="Genre",
            y="Movies",
            color="Movies",
            title="Movies by Genre"
        )

        fig_genre.update_layout(
            height=450
        )

        st.plotly_chart(
            fig_genre,
            use_container_width=True
        )

    st.divider()

    # ==========================================
    # CHART ROW 2
    # ==========================================

    left, right = st.columns(2)

    # -----------------------------
    # Success Rate by Genre
    # -----------------------------
    with left:

        success_genre = (
            filtered_df.groupby("genre")["success"]
            .mean()
            .reset_index()
        )

        success_genre["success"] *= 100

        fig_success = px.bar(
            success_genre,
            x="genre",
            y="success",
            color="success",
            title="Success Rate by Genre",
            labels={
                "genre": "Genre",
                "success": "Success Rate (%)"
            },
            color_continuous_scale="Viridis"
        )

        fig_success.update_layout(
            height=450
        )

        st.plotly_chart(
            fig_success,
            use_container_width=True
        )

    # -----------------------------
    # Correlation Heatmap
    # -----------------------------
    with right:

        corr = filtered_df[
            [
                "budget",
                "revenue",
                "popularity",
                "runtime",
                "vote_average",
                "success"
            ]
        ].corr()

        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Correlation Heatmap"
        )

        fig_corr.update_layout(
            height=450
        )

        st.plotly_chart(
            fig_corr,
            use_container_width=True
        )

    st.divider()

    st.subheader("📄 Dataset Preview")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=350
    )

    csv = filtered_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Filtered Dataset",
        data=csv,
        file_name="filtered_movies.csv",
        mime="text/csv"
    )


def statistics_page():

    st.title("📈 Statistical Analysis")

    st.caption("Hypothesis testing performed on the movie dataset")

    st.divider()

    # ==========================================
    # T-TEST
    # ==========================================

    success_popularity = df[df["success"] == 1]["popularity"]

    failure_popularity = df[df["success"] == 0]["popularity"]

    t_stat, p_value = ttest_ind(
        success_popularity,
        failure_popularity
    )

    st.subheader("📊 Independent T-Test")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "T Statistic",
            f"{t_stat:.4f}"
        )

    with col2:

        st.metric(
            "P Value",
            f"{p_value:.4f}"
        )

    if p_value < 0.05:

        st.success(
            "There is a statistically significant difference in popularity between successful and unsuccessful movies."
        )

    else:

        st.error(
            "No statistically significant difference was found."
        )

    st.divider()

    # ==========================================
    # CHI-SQUARE TEST
    # ==========================================

    contingency_table = pd.crosstab(
        df["genre"],
        df["success"]
    )

    chi2, chi_p, dof, expected = chi2_contingency(
        contingency_table
    )

    st.subheader("📊 Chi-Square Test")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Chi-Square",
        f"{chi2:.4f}"
    )

    c2.metric(
        "P Value",
        f"{chi_p:.4f}"
    )

    c3.metric(
        "Degrees of Freedom",
        dof
    )

    if chi_p < 0.05:

        st.success(
            "Genre has a statistically significant relationship with movie success."
        )

    else:

        st.warning(
            "No statistically significant relationship was found between genre and movie success."
        )

    st.divider()

    # ==========================================
    # SUMMARY
    # ==========================================

    st.subheader("📋 Statistical Summary")

    st.info("""
### Key Findings

• Successful movies tend to have higher popularity scores.

• The T-Test indicates that popularity differs significantly between successful and unsuccessful movies.

• The Chi-Square Test suggests that genre alone is not significantly associated with movie success.

• Popularity appears to be a stronger indicator of commercial success than genre.
""")


def model_page():

    st.title("🤖 Model Performance")

    st.caption("Evaluation of the Random Forest Classifier")

    st.divider()

    # ==========================================
    # PERFORMANCE METRICS
    # ==========================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{accuracy*100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision*100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{recall*100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{f1*100:.2f}%"
    )

    st.divider()

    # ==========================================
    # CLASSIFICATION REPORT
    # ==========================================

    st.subheader("📋 Classification Report")

    report_df = pd.DataFrame(report).transpose()

    report_df = report_df.round(3)

    st.dataframe(
        report_df,
        use_container_width=True
    )

    st.divider()

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================

    st.subheader("📊 Confusion Matrix")

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[
                "Predicted Unsuccessful",
                "Predicted Successful"
            ],
            y=[
                "Actual Unsuccessful",
                "Actual Successful"
            ],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 18},
            colorscale="Blues",
            showscale=True
        )
    )

    fig.update_layout(

        title="Confusion Matrix",

        xaxis_title="Predicted Label",

        yaxis_title="Actual Label",

        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )
    st.divider()

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    st.subheader("📈 Feature Importance")

    importance = pd.DataFrame({

        "Feature": [
            "Popularity",
            "Budget",
            "Vote Average",
            "Runtime"
        ],

        "Importance": [
            0.27,
            0.26,
            0.26,
            0.21
        ]

    })

    fig = px.bar(

        importance,

        x="Importance",

        y="Feature",

        orientation="h",

        color="Importance",

        title="Feature Importance"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # ==========================================
    # MODEL INTERPRETATION
    # ==========================================

    st.subheader("🧠 Model Interpretation")

    st.info(f"""
    The Random Forest model achieved an overall **accuracy of {accuracy*100:.2f}%**.

    The model achieved a **precision of {precision*100:.2f}%**, meaning most movies predicted as successful were actually successful.

    The **recall of {recall*100:.2f}%** indicates the model correctly identified most successful movies.

    The overall **F1-score of {f1*100:.2f}%** shows a good balance between precision and recall.

    The model performs well for predicting successful movies but is less effective at identifying unsuccessful ones due to the dataset being imbalanced.
    """)


def predict_page():

    st.title("🎯 Movie Success Prediction")

    st.caption(
        "Predict whether a movie is likely to become commercially successful.")

    st.divider()

    st.subheader("Enter Movie Details")

    col1, col2 = st.columns(2)

    with col1:

        budget = st.number_input(
            "Budget ($)",
            min_value=0,
            value=50000000,
            step=1000000
        )

        popularity = st.number_input(
            "Popularity",
            min_value=0.0,
            value=50.0
        )

    with col2:

        runtime = st.number_input(
            "Runtime (minutes)",
            min_value=30,
            value=120
        )

        vote_average = st.slider(
            "Vote Average",
            0.0,
            10.0,
            6.5,
            0.1
        )

    st.divider()

    if st.button("🎬 Predict Movie Success", use_container_width=True):

        input_data = pd.DataFrame(
            [[budget, popularity, runtime, vote_average]],
            columns=[
                "budget",
                "popularity",
                "runtime",
                "vote_average"
            ]
        )

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0]

        success_probability = probability[1] * 100

        st.subheader("📋 Movie Summary")

        summary = pd.DataFrame({
            "Feature": [
                "Budget",
                "Popularity",
                "Runtime",
                "Vote Average"
            ],
            "Value": [
                f"${budget:,.0f}",
                popularity,
                f"{runtime} mins",
                vote_average
            ]
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )
    # ==========================================
    # PREDICTION RESULT
    # ==========================================

        st.subheader("🎯 Prediction Result")

        if prediction == 1:
            st.success("🎉 Predicted Result: SUCCESSFUL MOVIE")
        else:
            st.error("❌ Predicted Result: UNSUCCESSFUL MOVIE")
        # ==========================================
        # PREDICTION PROBABILITIES
        # ==========================================

        st.subheader("📊 Prediction Probabilities")

        success_prob = probability[1] * 100
        failure_prob = probability[0] * 100

        col1, col2 = st.columns(2)

        with col1:
            st.metric("✅ Success", f"{success_prob:.2f}%")
            st.progress(success_prob / 100)

        with col2:
            st.metric("❌ Unsuccessful", f"{failure_prob:.2f}%")
            st.progress(failure_prob / 100)

            st.divider()
            # ==========================================
        # CONFIDENCE LEVEL
        # ==========================================

        st.divider()

        st.subheader("🎯 Confidence Level")

        confidence = max(success_prob, failure_prob)

        if confidence >= 90:
            st.success(f"Very High Confidence ({confidence:.2f}%)")

        elif confidence >= 75:
            st.info(f"High Confidence ({confidence:.2f}%)")

        elif confidence >= 60:
            st.warning(f"Moderate Confidence ({confidence:.2f}%)")

        else:
            st.error(f"Low Confidence ({confidence:.2f}%)")
        st.divider()

        st.subheader("📈 Success Probability Gauge")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=success_prob,
            number={"suffix": "%"},
            title={"text": "Predicted Success Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "green"},
                "steps": [
                    {"range": [0, 40], "color": "#ffcccc"},
                    {"range": [40, 70], "color": "#fff4b3"},
                    {"range": [70, 100], "color": "#ccffcc"}
                ]
            }
        ))

        fig.update_layout(height=350)

        st.plotly_chart(fig, use_container_width=True)

        # ==========================================
        # BUSINESS RECOMMENDATION
        # ==========================================

        st.divider()

        st.subheader("💼 Business Recommendation")

        if success_prob >= 85:

            st.success("""
        ### Strong Investment Candidate

        The model predicts a very high probability of commercial success.

        **Recommendation:**
        - Proceed with production.
        - Maintain the planned marketing strategy.
        - Focus on maximizing audience engagement.
        """)

        elif success_prob >= 60:

            st.info("""
        ### Moderate Investment Opportunity

        The movie has reasonable commercial potential.

        **Recommendation:**
        - Conduct additional market research.
        - Increase promotional activities.
        - Review production budget before release.
        """)

        else:

            st.warning("""
        ### High Investment Risk

        The predicted probability of success is relatively low.

        **Recommendation:**
        - Re-evaluate the production strategy.
        - Improve marketing plans.
        - Consider reducing financial risk before investment.
        """)


def insights_page():

    st.title("💡 Business Insights & Recommendations")

    st.caption(
        "Key findings derived from the exploratory data analysis and machine learning model.")

    st.divider()

    # ==========================================
    # BUSINESS INSIGHTS
    # ==========================================

    st.subheader("📊 Key Business Insights")

    st.success("""
### 1. Budget vs Revenue
- Budget and revenue show a **strong positive correlation (r = 0.76)**.
- Movies with higher production budgets generally generate higher revenues.
- However, the relationship is not perfect, indicating that a larger budget alone does not guarantee commercial success.

### 2. Genre Impact
- Movie genre has **minimal influence on commercial success**.
- Drama recorded the highest success rate (82.2%) while Science Fiction recorded the lowest (78.5%).
- The Chi-Square Test confirmed **no statistically significant relationship** between genre and movie success.

### 3. Popularity is the Strongest Indicator
- Popularity is the **most influential factor distinguishing successful and unsuccessful movies**.
- It was the only feature that showed a statistically significant difference during hypothesis testing.
- This suggests that audience interest plays a major role in predicting commercial performance.

### 4. Dataset Imbalance
- Approximately **81% of the movies in the dataset are labelled as successful**, resulting in a class imbalance.
- The model performs well at identifying successful movies but is less effective at detecting unsuccessful ones.
- Therefore, **accuracy alone should not be used to evaluate the model's performance**.

### 5. Most Important Features
- The Random Forest model identified **Popularity, Budget, and Vote Average** as the most important predictors of movie success.
- Runtime contributed less to the prediction, while genre showed very little predictive value.

### 6. Runtime Shows Little Influence
- Runtime has **almost no correlation with commercial success**.
- Longer movies are not necessarily more successful than shorter movies.
- Other factors such as popularity and audience reception have a much greater impact.
""")

    st.divider()

    # ==========================================
    # RECOMMENDATIONS
    # ==========================================

    st.subheader("🎯 Business Recommendations")

    st.success("""
    ### 📈 1. Focus on Audience Engagement

    Popularity was identified as the strongest predictor of commercial success in this analysis.

    **Recommendation**
    - Increase marketing and promotional campaigns before release.
    - Build audience awareness through digital and social media.
    - Track audience engagement throughout the marketing campaign.
    """)

    st.info("""
    ### 🎬 2. Do Not Base Decisions Solely on Genre

    The statistical analysis found no significant relationship between movie genre and commercial success.

    **Recommendation**
    - Avoid selecting projects based only on genre.
    - Evaluate movies using measurable business factors such as budget, popularity and audience ratings.
    - Support green-light decisions with data rather than assumptions.
    """)

    st.warning("""
    ### 🤖 3. Use the Prediction Model as a Decision-Support Tool

    The Random Forest model provides useful predictions but should complement, not replace, business judgement.

    **Recommendation**
    - Use the model during the early evaluation stage.
    - Combine predictions with market research and financial analysis.
    - Review high-budget projects before making final investment decisions.
    """)

    st.info("""
    ### ⚖️ 4. Improve Decision Reliability

    The dataset contains a higher proportion of successful movies, making unsuccessful movies more difficult for the model to identify.

    **Recommendation**
    - Interpret predictions alongside model confidence.
    - Pay additional attention to projects with moderate prediction probabilities.
    - Continue validating predictions with historical and market data.
    """)

    st.success("""
    ### 📂 5. Use Batch Prediction for Portfolio Evaluation

    The Upload & Batch Prediction feature enables multiple movie projects to be analysed simultaneously.

    **Recommendation**
    - Compare several projects before allocating budgets.
    - Identify high-potential projects more efficiently.
    - Support investment and portfolio planning using data-driven predictions.
    """)

    st.divider()

    # ==========================================
    # CONCLUSION
    # ==========================================

    st.subheader("📌 Conclusion")

    st.write("""
This project successfully integrates **Exploratory Data Analysis (EDA), Statistical Testing, Machine Learning, and Interactive Data Visualisation** to analyse movie performance and predict commercial success.

The analysis revealed that **Popularity, Budget, and Vote Average** are the most influential factors affecting movie success, while **Genre and Runtime** contribute relatively little. The Random Forest model provides a practical decision-support tool for evaluating potential movie performance.

Although the model demonstrates good overall predictive performance, future improvements such as addressing class imbalance and incorporating additional business features would further enhance its accuracy and reliability.
""")

    st.divider()


if selected == "Home":
    home_page()

elif selected == "Dashboard":
    dashboard_page()

elif selected == "Statistics":
    statistics_page()

elif selected == "Model":
    model_page()

elif selected == "Predict":
    predict_page()

elif selected == "Insights":
    insights_page()
