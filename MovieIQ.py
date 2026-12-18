
import streamlit as st

st.set_page_config(
    page_title="MovieIQ Dashboard",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 MovieIQ")
st.subheader("Movie Success Prediction Dashboard")

st.write(
    "Welcome to MovieIQ! "
    "Explore movie data and understand what makes a movie successful."
)

st.info("Your MovieIQ dashboard project has started successfully!")

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a section",
    ["Home", "Movie Analysis", "Success Prediction"]
)

if page == "Home":
    st.header("Welcome to MovieIQ")
    st.write("Your movie analytics dashboard.")

elif page == "Movie Analysis":
    st.header("Movie Analysis")
    st.write("We will add movie charts here.")

elif page == "Success Prediction":
    st.header("Movie Success Prediction")
    st.write("We will add the machine learning model here.")
