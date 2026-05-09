import streamlit as st   # Streamlit is used to create web app
import pandas as pd      # pandas for data handling
import re                # re for text cleaning
# sklearn for TF-IDF and similarity calculation
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
plt.style.use('seaborn-v0_8')


# PAGE CONFIGURATION 
# This sets the page title and layout of the Streamlit app, 
# and displays the main heading

st.set_page_config(page_title="AI Resume Screening System", layout="wide")

st.title("AI-Based Resume Screening & Candidate Ranking System")
st.markdown("This system ranks candidates based on Job Description matching using NLP techniques.")


# LOAD DATASET
@st.cache_data

def load_data():
    df = pd.read_csv("AI_Resume_Screening.csv")
    return df

try:
    df = load_data()

    # Rename columns
    df = df.rename(columns={
        'Job Role': 'Role',
        'Experience (Years)': 'Experience',
        'AI Score (0-100)': 'AI_Score'
    })

    # Create Resume_Text column
    df['Resume_Text'] = (
        df['Skills'].astype(str) + ' ' +
        df['Education'].astype(str) + ' ' +
        df['Certifications'].astype(str) + ' ' +
        df['Role'].astype(str)
    )

except:
    st.error("Dataset file not found. Please place AI_Resume_Screening.csv in the project folder.")
    st.stop()

# TEXT CLEANING FUNCTION
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# CLEAN RESUME TEXT
df['Clean_Resume'] = df['Resume_Text'].apply(clean_text)

# JOB DESCRIPTION INPUT

st.subheader(" Select Job Description")

job_roles = {
    "Data Analyst":
    "Python SQL Power BI Excel Data Visualization Pandas NumPy",

    "Data Scientist":
    "Machine Learning Python Deep Learning Statistics NLP TensorFlow",

    "Python Developer":
    "Python Django Flask APIs SQL Git",

    "Business Analyst":
    "Excel Power BI SQL Communication Reporting",

    "Machine Learning Engineer":
    "Python Machine Learning Scikit-learn TensorFlow NLP"
}

# # Role Selection
selected_role = st.selectbox(
    "Choose Job Role",
    list(job_roles.keys())
)

# # Auto-filled Job Description
job_description = st.text_area(
    "Job Description",
    value=job_roles[selected_role],
    height=120
)

# FILTERS

min_score = st.slider(
    "Minimum Match Score",
    0,
    100,
    10
)
# RUN SCREENING
if st.button(" Run Screening"):
    if job_description.strip() == "":
        st.warning("Please enter a valid job description.")
        st.stop()

    # Clean job description
    job_clean = clean_text(job_description)

    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(stop_words='english')

    vectors = tfidf.fit_transform(
        df['Clean_Resume'].tolist() + [job_clean]
    )

    # Cosine Similarity
    similarity_scores = cosine_similarity(vectors[-1], vectors[:-1]).flatten()

    # Convert into percentage
    df['Match_Score'] = (similarity_scores * 300).clip(0, 100).round(2)

        # Apply filters
    filtered_df = df.copy()

    filtered_df = filtered_df[
    filtered_df['Role'] == selected_role
    ]

    filtered_df = filtered_df[
        filtered_df['Match_Score'] >= min_score
    ]

    # Sort candidates
    filtered_df = filtered_df.sort_values(
        by='Match_Score',
        ascending=False
    )

 # DASHBOARD METRICS
    st.subheader("Dashboard Overview")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric("Total Candidates", len(filtered_df))

    with m2:
        avg_score = round(filtered_df['Match_Score'].mean(), 2) if len(filtered_df) > 0 else 0
        st.metric("Average Match Score", avg_score)

    with m3:
        top_score = round(filtered_df['Match_Score'].max(), 2) if len(filtered_df) > 0 else 0
        st.metric("Highest Match Score", top_score)

# TOP CANDIDATES TABLE
    st.subheader("Top Ranked Candidates")

    if filtered_df.empty:
        st.warning("No candidates found for selected filters.")

    else:

        st.dataframe(
            filtered_df[[
                'Name',
                'Role',
                'Skills',
                'Experience',
                'Match_Score'
            ]].head(10),
            use_container_width=True
        )

 # BAR CHART - TOP CANDIDATES
    st.subheader("Top 5 Candidates")

    top5 = filtered_df.head(5)

    fig1, ax1 = plt.subplots(figsize=(5, 3))
    ax1.bar(
    top5['Name'],
    top5['Match_Score'],
    edgecolor='black',
    linewidth=2
)
    ax1.set_xlabel("Candidate Name")
    ax1.set_ylabel("Match Score")
    ax1.set_title("Top Candidate Match Scores")
    plt.xticks(rotation=15)

    st.pyplot(fig1)

# Experience Distribution
    st.subheader("Experience Distribution")

    fig2, ax2 = plt.subplots(figsize=(4,3))

    ax2.hist(
    filtered_df['Experience'],
    bins=5,
    edgecolor='black',
    linewidth=2
)

    ax2.set_xlabel("Years of Experience")
    ax2.set_ylabel("Number of Candidates")
    ax2.set_title("Candidate Experience Distribution")

    plt.tight_layout()

    st.pyplot(fig2)

# SKILLS ANALYSIS
    st.subheader("🛠 Most Common Skills")

    all_skills = []

    for skill in filtered_df['Skills']:
        skill_list = str(skill).split(',')
        all_skills.extend([s.strip() for s in skill_list])

    skills_series = pd.Series(all_skills)
    top_skills = skills_series.value_counts().head(10)

    fig3, ax3 = plt.subplots(figsize=(5, 3))
    ax3.bar(
      top_skills.index,
      top_skills.values,
      edgecolor='black',
      linewidth=2
)
    ax3.set_xlabel("Skills")
    ax3.set_ylabel("Count")
    ax3.set_title("Top Skills")
    plt.xticks(rotation=30)
    
    st.pyplot(fig3)

 # DOWNLOAD RESULTS
    st.subheader("Download Results")

    csv = filtered_df.to_csv(index=False).encode('utf-8')

    st.download_button(
    label="Download Screening Results",
    data=csv,
    file_name="screening_results.csv",
    mime="text/csv")
