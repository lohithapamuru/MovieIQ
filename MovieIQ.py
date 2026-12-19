
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast

from scipy.stats import ttest_ind, chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

st.set_page_config(
    page_title="MovieIQ",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 MovieIQ")
st.subheader("Predictive Analytics on Film Success")
st.write("Discover what influences movie success using data analytics and machine learning.")

DATA_URL = "https://raw.githubusercontent.com/rengalv/Movies-Data-Analysis-Grab-a-Popcorn/master/tmdb_5000_movies.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

try:
    movies = load_data()
except Exception:
    st.error("Could not load the online dataset. Please check your internet connection.")
    uploaded = st.file_uploader("Upload tmdb_5000_movies.csv", type="csv")
    if uploaded is None:
        st.stop()
    movies = pd.read_csv(uploaded)

required = [
    "budget", "revenue", "popularity",
    "runtime", "vote_average", "title", "genres"
]

missing = [c for c in required if c not in movies.columns]

if missing:
    st.error(f"Dataset is missing these columns: {missing}")
    st.stop()

def get_genre(value):
    try:
        items = ast.literal_eval(value)
        if items:
            return items[0]["name"]
    except (ValueError, TypeError, SyntaxError, KeyError):
        pass
    return "Unknown"

movies["genre"] = movies["genres"].apply(get_genre)

movies["success"] = np.where(
    movies["revenue"] > movies["budget"], 1, 0
)

clean = movies[
    (movies["budget"] > 0) &
    (movies["revenue"] > 0)
].copy()

clean = clean.replace([np.inf, -np.inf], np.nan)
clean = clean.dropna(
    subset=["budget", "revenue", "popularity", "runtime", "vote_average"]
)

if len(clean) < 20 or clean["success"].nunique() < 2:
    st.error("Not enough valid data to train the prediction model.")
    st.stop()

st.sidebar.title("MovieIQ Navigation")
page = st.sidebar.radio(
    "Choose a section",
    ["Home", "Movie Analysis", "Statistical Analysis", "Success Prediction"]
)

if page == "Home":
    st.header("Welcome to MovieIQ")
    st.write(
        "MovieIQ analyses historical movie information "
        "to understand the factors associated with commercial success."
    )

    a, b, c = st.columns(3)
    a.metric("Total Movies", f"{len(movies):,}")
    b.metric("Usable Movies", f"{len(clean):,}")
    c.metric("Features", "5")

    st.subheader("Business Objective")
    st.write(
        "To analyse movie characteristics and build a machine learning "
        "model that predicts whether a movie's revenue may exceed its budget."
    )

    st.subheader("Business Problem")
    st.write(
        "Movie production involves financial risk. Producers and investors "
        "need insights from historical data to support better decisions."
    )

    st.subheader("Dataset Preview")
    st.dataframe(movies[required].head(10), use_container_width=True)

    st.subheader("Data Quality")
    st.write("Missing values in required columns:")
    st.dataframe(movies[required].isnull().sum())

    st.write("Movies with zero budget:", int((movies["budget"] == 0).sum()))
    st.write("Movies with zero revenue:", int((movies["revenue"] == 0).sum()))

    st.subheader("Movie Success Definition")
    st.write("Success = 1 when revenue is greater than budget; otherwise Success = 0.")

elif page == "Movie Analysis":
    st.header("📊 Exploratory Data Analysis")

    st.subheader("1. Movie Budget vs Revenue")
    fig, ax = plt.subplots()
    ax.scatter(clean["budget"], clean["revenue"], alpha=0.5)
    ax.set_xlabel("Budget")
    ax.set_ylabel("Revenue")
    ax.set_title("Budget vs Revenue")
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Insight: This chart compares production budgets with box-office "
        "revenue. Points above the equal-value line represent movies "
        "earning more than their budgets."
    )

    st.subheader("2. Most Common Movie Genres")
    genre_counts = clean["genre"].value_counts().head(10)
    st.bar_chart(genre_counts)
    st.write(
        "Insight: This chart shows the ten most frequently occurring "
        "primary genres in the cleaned dataset."
    )

    st.subheader("3. Success by Genre")
    genre_success = clean.groupby("genre")["success"].mean().sort_values(ascending=False).head(10)
    st.bar_chart(genre_success)
    st.write(
        "Insight: The chart compares the proportion of successful movies "
        "across genres. It does not prove that genre causes success."
    )

    st.subheader("4. Average Features by Success")
    feature_summary = clean.groupby("success")[
        ["popularity", "runtime", "vote_average"]
    ].mean()
    feature_summary.index = ["Not Successful", "Successful"]
    st.bar_chart(feature_summary)
    st.write(
        "Insight: Compare average popularity, runtime and ratings "
        "between the two success groups."
    )

    st.subheader("5. Correlation Heatmap")
    corr = clean[
        ["budget", "revenue", "popularity", "runtime", "vote_average"]
    ].corr()

    fig, ax = plt.subplots()
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Feature Correlation")
    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Insight: Correlation measures how numerical variables move "
        "together. Correlation does not establish causation."
    )

elif page == "Statistical Analysis":
    st.header("📈 Statistical Analysis")

    successful = clean[clean["success"] == 1]
    unsuccessful = clean[clean["success"] == 0]

    st.subheader("1. Independent Samples T-test")
    st.write("Question: Is average popularity different between successful and unsuccessful movies?")
    st.write("H0: Both groups have equal average popularity.")
    st.write("H1: Their average popularity is different.")

    t_stat, p_value = ttest_ind(
        successful["popularity"],
        unsuccessful["popularity"],
        equal_var=False,
        nan_policy="omit"
    )

    st.write(f"T-statistic: {t_stat:.4f}")
    st.write(f"P-value: {p_value:.6f}")

    if p_value < 0.05:
        st.success("The difference is statistically significant at the 5% level.")
    else:
        st.info("There is insufficient evidence of a difference at the 5% level.")

    st.subheader("2. Chi-square Test")
    st.write("Question: Is primary genre associated with movie success?")
    top_genres = clean["genre"].value_counts().head(10).index
    genre_data = clean[clean["genre"].isin(top_genres)]

    table = pd.crosstab(genre_data["genre"], genre_data["success"])
    chi_stat, chi_p, dof, expected = chi2_contingency(table)

    st.write(f"Chi-square statistic: {chi_stat:.4f}")
    st.write(f"P-value: {chi_p:.6f}")
    st.write(f"Degrees of freedom: {dof}")

    if chi_p < 0.05:
        st.success("Genre and success are statistically associated at the 5% level.")
    else:
        st.info("There is insufficient evidence of an association at the 5% level.")

    st.caption("Statistical significance does not prove causation.")

elif page == "Success Prediction":
    st.header("🤖 Movie Success Prediction")
    st.write("Enter movie details to estimate the likelihood of commercial success.")

    features = ["budget", "popularity", "runtime", "vote_average", "genre"]
    X = clean[features]
    y = clean["success"]

    numeric_features = ["budget", "popularity", "runtime", "vote_average"]

    numeric_transform = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    genre_transform = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numbers", numeric_transform, numeric_features),
        ("genre", genre_transform, ["genre"])
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    st.subheader("Model Evaluation")
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{accuracy_score(y_test, predictions):.2%}")
    b.metric("Precision", f"{precision_score(y_test, predictions, zero_division=0):.2%}")
    c.metric("Recall", f"{recall_score(y_test, predictions, zero_division=0):.2%}")

    st.write("Confusion Matrix")
    st.dataframe(
        pd.DataFrame(
            confusion_matrix(y_test, predictions),
            index=["Actual Not Successful", "Actual Successful"],
            columns=["Predicted Not Successful", "Predicted Successful"]
        )
    )

    st.caption(
        "The model uses budget, popularity, runtime, vote average and "
        "genre. Revenue is excluded from the input features to avoid "
        "target leakage. Popularity and ratings may not be known before release."
    )

    st.subheader("Try a Movie Prediction")

    with st.form("prediction_form"):
        budget = st.number_input("Movie Budget", min_value=1, value=50000000)
        popularity = st.number_input("Popularity", min_value=0.0, value=30.0)
        runtime = st.number_input("Runtime in minutes", min_value=1, value=120)
        rating = st.slider("Expected Vote Average", 0.0, 10.0, 7.0)
        genres = sorted(clean["genre"].unique())
        genre = st.selectbox("Movie Genre", genres)
        submitted = st.form_submit_button("Predict Movie Success")

    if submitted:
        new_movie = pd.DataFrame([{
            "budget": budget,
            "popularity": popularity,
            "runtime": runtime,
            "vote_average": rating,
            "genre": genre
        }])

        result = model.predict(new_movie)[0]
        probability = model.predict_proba(new_movie)[0][1]

        st.metric("Estimated Success Probability", f"{probability:.1%}")

        if result == 1:
            st.success("Prediction: Potentially Successful (Revenue > Budget)")
        else:
            st.warning("Prediction: Potentially Not Successful (Revenue ≤ Budget)")

    st.caption(
        "This is an educational model based on historical data, not a "
        "guarantee of future box-office performance."
    )

st.divider()
st.caption("MovieIQ | Python • Pandas • Scikit-learn • Streamlit")
