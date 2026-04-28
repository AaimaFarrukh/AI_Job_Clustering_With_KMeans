import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# -------------------------
# 🔥 Skill Normalization Dictionary (PRO LEVEL)
# -------------------------
SKILL_MAP = {
    # AI / ML
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "deep learning": "deep_learning",
    "artificial intelligence": "artificial_intelligence",
    "ai": "artificial_intelligence",

    # Data
    "data science": "data_science",
    "data analysis": "data_analysis",
    "data analytics": "data_analysis",

    # Dev
    "web development": "web_development",
    "frontend": "frontend_development",
    "backend": "backend_development",
    "full stack": "full_stack",

    # Tools
    "power bi": "power_bi",
    "tableau": "tableau",
    "excel": "excel",

    # Cloud
    "amazon web services": "aws",
    "aws": "aws",
    "google cloud": "gcp",
    "gcp": "gcp",

    # NLP
    "natural language processing": "nlp",
    "nlp": "nlp"
}

# -------------------------
# 🔥 Normalize Skills
# -------------------------
def normalize_skills(text):
    text = str(text).lower()

    # Replace phrases first (important!)
    for key, value in SKILL_MAP.items():
        text = text.replace(key, value)

    return text

# -------------------------
# Clean skills column
# -------------------------
def clean_skills(skills):
    skills = str(skills).lower()

    # Remove brackets & quotes
    skills = re.sub(r'[\[\]\'"]', '', skills)

    # Normalize important skills
    skills = normalize_skills(skills)

    # Replace separators
    skills = skills.replace(",", " ")
    skills = skills.replace("|", " ")

    # Remove extra spaces
    skills = re.sub(r'\s+', ' ', skills).strip()

    return skills

# -------------------------
# Clean general text
# -------------------------
def clean_text(text):
    text = str(text).lower()

    # Normalize skills inside text too 🔥
    text = normalize_skills(text)

    # Remove special characters
    text = re.sub(r'[^a-zA-Z_ ]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# -------------------------
# Load dataset
# -------------------------
def load_data(path):
    df = pd.read_csv(path)

    df = df[['job_title', 'skills']].dropna()

    df['job_title'] = df['job_title'].apply(clean_text)
    df['skills'] = df['skills'].apply(clean_skills)

    df['text'] = df['job_title'] + " " + df['skills']

    return df

# -------------------------
# TF-IDF (WITH N-GRAMS 🔥)
# -------------------------
#Term Frequency-Inverse Document Frequency
def vectorize(text):
    vectorizer = TfidfVectorizer(
        max_features=500,
        ngram_range=(1, 2),   # 🔥 big upgrade
        stop_words='english'
    )
    X = vectorizer.fit_transform(text)
    return X, vectorizer