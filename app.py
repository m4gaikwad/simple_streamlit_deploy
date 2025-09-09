import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(layout="wide")

st.title("Iris Dataset EDA with Streamlit")

# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_df['species'] = iris.target_names[iris.target]

st.header("1. Data Preview")
st.write(iris_df.head())

st.header("2. Dataset Statistics")
st.write(iris_df.describe())

st.header("3. Species Distribution")
fig, ax = plt.subplots()
sns.countplot(x='species', data=iris_df, ax=ax)
st.pyplot(fig)

st.header("4. Feature Distribution by Species")
selected_feature = st.selectbox("Select a feature to visualize:", iris.feature_names)

fig, ax = plt.subplots()
sns.histplot(data=iris_df, x=selected_feature, hue='species', kde=True, ax=ax)
st.pyplot(fig)

st.header("5. Pairplot of Features")
st.write("Visualizing relationships between all features.")
if st.checkbox("Show Pairplot (may take a moment)"):
    fig = sns.pairplot(iris_df, hue='species')
    st.pyplot(fig)

st.sidebar.header("About This App")
st.sidebar.info(
    "This is a simple Streamlit application for exploring the classic Iris dataset. "
    "It demonstrates basic data preview, statistics, and visualization capabilities."
)
