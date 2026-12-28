
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="AI Usage Behaviour Segmentation",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load project results

df = pd.read_csv("results/final_clustered_users.csv")
summary = pd.read_csv("results/cluster_summary.csv")
comparison = pd.read_csv("results/model_comparison.csv")
profiles = pd.read_csv("results/cluster_profiles.csv")

features = [
    col for col in df.columns
    if col not in ["Cluster", "Cluster_Name"]
]

# Dashboard styling

st.markdown("""
<style>
[data-testid="stSidebar"] {
    display: none;
}
.block-container {
    padding-top: 3rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}
h1 {
    text-align: center;
}
h2 {
    color: #38BDF8;
}
[data-testid="stMetric"] {
    border: 1px solid #64748B;
    padding: 20px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("AI Usage Behaviour Segmentation")

st.markdown(
    "<p style='text-align:center;'>"
    "Unsupervised Machine Learning | "
    "Voidmain Technologies | Task 7"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# SECTION 1: PROJECT OVERVIEW

st.header("01. Project Overview")

st.write("""
This project analyses AI usage behaviour and identifies
exploratory user groups using unsupervised machine learning.
""")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Respondents", len(df))
c2.metric("Survey Features", len(features))
c3.metric("Algorithms", 3)
c4.metric("User Groups", 3)

fig = px.pie(
    summary,
    names="User_Group",
    values="Respondents",
    hole=0.45,
    title="AI User Segmentation",
    color_discrete_sequence=px.colors.qualitative.Set2
)

st.plotly_chart(fig, use_container_width=True)

st.dataframe(summary, hide_index=True)

st.divider()

# SECTION 2: DATA ANALYSIS

st.header("02. Exploratory Data Analysis")

st.write("""
The dataset contains information about AI tool preferences,
usage purposes, technology interests and concerns.
""")

st.subheader("Dataset Preprocessing")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Original Columns", 9)
c2.metric("Cleaned Columns", 8)
c3.metric("Encoded Features", 70)
c4.metric("Missing Values", int(df[features].isna().sum().sum()))

for i, feature in enumerate(features, start=1):

    st.subheader(f"2.{i} {feature}")

    counts = df[feature].value_counts().reset_index()
    counts.columns = ["Response", "Count"]

    fig = px.bar(
        counts,
        x="Count",
        y="Response",
        orientation="h",
        color="Count",
        color_continuous_scale="Blues",
        text="Count"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        height=420,
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# SECTION 3: CLUSTERING ALGORITHMS

st.header("03. Clustering Algorithms")

st.subheader("3.1 K-Means Clustering")

st.write("""
K-Means divides respondents into groups based on
similarity between their encoded survey responses.
""")

c1, c2 = st.columns(2)

c1.image(
    "results/elbow_method.png",
    caption="Elbow Method"
)

c2.image(
    "results/silhouette_analysis.png",
    caption="Silhouette Analysis"
)

st.info("Selected K-Means configuration: K = 3")

st.subheader("3.2 Hierarchical Clustering")

st.write("""
Hierarchical clustering builds a tree-like structure
by combining similar groups.
""")

st.image(
    "results/dendrogram.png",
    caption="Hierarchical Clustering Dendrogram"
)

st.info("Best tested configuration: Average linkage, K = 2")

st.subheader("3.3 DBSCAN Clustering")

st.write("""
DBSCAN identifies dense groups and marks isolated
respondents as noise.
""")

dbscan = pd.read_csv("results/dbscan_evaluation.csv")

st.dataframe(dbscan, hide_index=True)

fig = px.scatter(
    dbscan.dropna(subset=["Silhouette"]),
    x="Coverage_Percent",
    y="Silhouette",
    color="Min_Samples",
    hover_data=["Epsilon", "Clusters", "Noise_Points"],
    title="DBSCAN: Coverage vs Silhouette Score"
)

st.plotly_chart(fig, use_container_width=True)

st.warning("""
The highest-scoring DBSCAN configuration excluded
1,466 respondents as noise.
""")

st.divider()

# SECTION 4: MODEL COMPARISON

st.header("04. Model Performance Comparison")

st.dataframe(comparison, hide_index=True)

st.caption("""
DBSCAN metrics are calculated only on non-noise
respondents, so they must be interpreted with coverage.
""")

metrics = {
    "Silhouette": "Silhouette Score",
    "Davies_Bouldin": "Davies-Bouldin Index",
    "Calinski_Harabasz": "Calinski-Harabasz Score",
    "Coverage_Percent": "Data Coverage (%)",
    "Noise_Points": "Noise Points"
}

for metric, title in metrics.items():

    fig = px.bar(
        comparison,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".3f",
        title=title
    )

    fig.update_layout(
        showlegend=False,
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

st.success("Selected Model: K-Means with 3 Clusters")

st.write("""
K-Means was selected for exploratory segmentation
because it covers all respondents and produces
relatively balanced groups.
""")

st.divider()

# SECTION 5: CLUSTER ANALYSIS

st.header("05. AI User Group Analysis")

for cluster_id in sorted(df["Cluster"].unique()):

    selected = df[df["Cluster"] == cluster_id]

    group_name = selected["Cluster_Name"].iloc[0]

    st.subheader(
        f"5.{cluster_id + 1} {group_name}"
    )

    c1, c2 = st.columns(2)

    c1.metric("Respondents", len(selected))

    c2.metric(
        "Percentage",
        f"{len(selected) / len(df) * 100:.2f}%"
    )

    group_profiles = profiles[
        profiles["Cluster"] == cluster_id
    ]

    st.dataframe(group_profiles, hide_index=True)

    feature = st.selectbox(
        "Explore survey question",
        features,
        key=f"cluster_feature_{cluster_id}"
    )

    counts = selected[feature].value_counts().reset_index()
    counts.columns = ["Response", "Count"]

    fig = px.bar(
        counts,
        x="Count",
        y="Response",
        orientation="h",
        color="Response",
        text="Count"
    )

    fig.update_layout(
        showlegend=False,
        height=400,
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

# SECTION 6: FINAL CONCLUSION

st.header("06. Final Conclusion")

st.success("Final Model: K-Means Clustering (K = 3)")

st.dataframe(summary, hide_index=True)

st.subheader("Key Findings")

st.markdown("""
- ChatGPT is the most preferred AI tool in the dataset.
- Three exploratory AI user groups were identified.
- ChatGPT-oriented users show greater interest in learning.
- Content-oriented users show greater interest in writing.
- Research-oriented users frequently prefer Perplexity.
- AI tool preferences and usage purposes are the main
  differences between the groups.
""")

st.subheader("Model Limitations")

st.warning("""
The K-Means silhouette score is approximately 0.0487,
indicating weak cluster separation.

The identified groups should be treated as exploratory
profiles rather than definitive behavioural categories.

DBSCAN achieved a higher silhouette score on a very
small subset but excluded most respondents.
""")

st.subheader("Download Project Results")

c1, c2 = st.columns(2)

c1.download_button(
    "Download Cluster Summary",
    summary.to_csv(index=False),
    file_name="cluster_summary.csv",
    mime="text/csv"
)

c2.download_button(
    "Download Model Comparison",
    comparison.to_csv(index=False),
    file_name="model_comparison.csv",
    mime="text/csv"
)

st.divider()

st.markdown("""
<p style="text-align:center;">
AI Usage Behaviour Segmentation<br>
Machine Learning Internship | Task 7<br>
Voidmain Technologies
</p>
""", unsafe_allow_html=True)
