import streamlit as st
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from main import run, parallel_kmeans
from utils import vectorize

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="AI Job Clustering",
    page_icon="🚀",
    layout="wide"
)

# -------------------------
# 🔥 ADVANCED DARK GLASS UI
# -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #050607 0%, #0c0f14 100%);
    color: #e6eef7;
    font-family: 'Inter', sans-serif;
}

/* Header */
.header {
    display: flex;
    align-items: center;
    gap: 1rem;
}

.logo {
    width:60px;
    height:60px;
    border-radius:12px;
    background: linear-gradient(135deg,#00d4ff,#6ee7b7);
    display:flex;
    align-items:center;
    justify-content:center;
    font-weight:800;
    color:#00121a;
}

/* Cards */
.card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.05);
    padding: 16px;
    border-radius: 12px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.4);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c0f14, #090b10);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg,#00d4ff,#6ee7b7);
    color: black;
    font-weight: bold;
    border-radius: 10px;
}

/* Inputs */
.stSlider, .stSelectbox {
    background: rgba(255,255,255,0.02);
    padding: 6px;
    border-radius: 8px;
}

/* Tabs */
button[data-baseweb="tab"] {
    background: rgba(255,255,255,0.02);
    border-radius: 8px;
}

/* Dataframe */
.dataframe tbody tr:nth-child(odd){
    background: rgba(255,255,255,0.01);
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# 🔥 HEADER
# -------------------------
st.markdown("""
<div class="header">
    <div class="logo">AI</div>
    <div>
        <h1 style="margin:0">Job Skill Clustering</h1>
        <div style="color:gray">Parallel KMeans • TF-IDF • PCA Dashboard</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------
# 🔥 SIDEBAR
# -------------------------
with st.sidebar:
    st.markdown("## ⚙️ Controls")

    run_btn = st.button("🚀 Run Clustering")

    k = st.slider("Clusters (k)", 2, 10, 4)
    processes_input = st.selectbox("Processes", [1, 2, 4], index=1)

    st.markdown("---")
    st.info("Parallel KMeans + NLP based clustering")

# -------------------------
# 🔥 TOP METRICS (STATIC BEFORE RUN)
# -------------------------
colA, colB, colC = st.columns(3)

colA.markdown('<div class="card">Dataset<br><b>Jobs CSV</b></div>', unsafe_allow_html=True)
colB.markdown('<div class="card">Clusters<br><b>Dynamic</b></div>', unsafe_allow_html=True)
colC.markdown(f'<div class="card">Processes<br><b>{processes_input}</b></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------
# 🔥 RUN
# -------------------------
if run_btn:

    with st.spinner("Running clustering... ⏳"):

        df, _, processes, times, _, _ = run()

        X, _ = vectorize(df['text'])
        model = parallel_kmeans(X, k=k, n_processes=processes_input)
        labels = model.predict(X)

    df['Cluster'] = labels

    # -------------------------
    # 🔥 METRICS AFTER RUN
    # -------------------------
    col1, col2, col3 = st.columns(3)

    # -------------------------
    # 🔥 TABS
    # -------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data",
        "📍 Visualization",
        "⚡ Performance",
        "🔥 Insights"
    ])

    # -------------------------
    # TAB 1
    # -------------------------
    with tab1:
        st.subheader("Clustered Jobs")

        search = st.text_input("Search Job Title")

        filtered_df = df[df['job_title'].str.contains(search.lower(), na=False)]

        st.dataframe(
            filtered_df[['job_title', 'skills', 'Cluster']],
            use_container_width=True
        )

        st.subheader("Cluster Distribution")
        st.bar_chart(df['Cluster'].value_counts())

    # -------------------------
    # TAB 2
    # -------------------------
    with tab2:
        st.subheader("PCA Visualization")

        X_dense = X.toarray()
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X_dense)

        fig, ax = plt.subplots()

        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis')

        ax.set_title("Cluster Visualization")
        st.pyplot(fig)

    # -------------------------
    # TAB 3
    # -------------------------
    with tab3:
        st.subheader("Performance")

        fig2, ax2 = plt.subplots()
        ax2.plot(processes, times, marker='o')

        ax2.set_xlabel("Processes")
        ax2.set_ylabel("Time")
        st.pyplot(fig2)

    # -------------------------
    # TAB 4
    # -------------------------
    with tab4:
        st.subheader("Top Skills per Cluster")

        from main import get_top_skills_per_cluster

        top_skills = get_top_skills_per_cluster(df, labels)

        for cluster, skills in top_skills.items():
            with st.expander(f"Cluster {cluster}"):
                st.write(", ".join([skill for skill, _ in skills]))

# -------------------------
# 🔥 IDLE STATE
# -------------------------
else:
    st.markdown("""
    <div class="card">
        <h3>Ready to run 🚀</h3>
        <p style="color:gray">Click <b>Run Clustering</b> from sidebar to start analysis.</p>
    </div>
    """, unsafe_allow_html=True)