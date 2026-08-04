import streamlit as st
import torch
import pandas as pd
import re
import io
from sentence_transformers import SentenceTransformer, util
import PyPDF2
import docx

st.set_page_config(page_title="Resume Analyzer & Job Recommender", layout="wide")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2', device=device)

model = load_model()

def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join([para.text for para in doc.paragraphs])

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\-\+\#]', ' ', text)
    return text.strip()

raw_data = """
Machine Learning Engineer::Looking for ML Engineer skilled in Python, PyTorch, TensorFlow, deep learning, and model deployment.
Data Scientist::Seeking Data Scientist with experience in Python, Pandas, NumPy, statistics, and data visualization tools.
Python Backend Developer::Backend developer needed with strong Python, Flask, Django, REST API, and database skills.
NLP Engineer::NLP Engineer role requiring spaCy, Sentence Transformers, text processing, and Python experience.
Frontend Developer (React)::Frontend developer with React, JavaScript, HTML, CSS, and UI design experience.
Data Analyst::Data Analyst position requiring Excel, SQL, Power BI, Python, and strong communication skills.
AI Research Intern::AI Research Intern to work on NLP, machine learning models, Python, and research implementation.
Full Stack Developer::Full stack developer with Python, JavaScript, React, Node.js, Git, and API development experience.
DevOps Engineer::DevOps engineer needed with Docker, Kubernetes, AWS, Linux, and CI/CD pipeline experience.
Software Engineer - Python::Software engineer role requiring strong Python fundamentals, Git, problem-solving, and teamwork.
Business Intelligence Analyst::BI Analyst with Power BI, Tableau, SQL, data analysis, and business communication skills.
Computer Vision Engineer::Computer Vision Engineer with OpenCV, PyTorch, deep learning, and image processing expertise.
"""

titles = []
descriptions = []
for line in raw_data.strip().split("\n"):
    parts = line.split("::")
    titles.append(parts[0].strip())
    descriptions.append(parts[1].strip())

jobs_df = pd.DataFrame({"title": titles, "description": descriptions})

skills_raw = "python,java,c++,sql,machine learning,deep learning,pytorch,tensorflow,nlp,data analysis,data science,excel,power bi,tableau,html,css,javascript,react,node.js,django,flask,aws,azure,docker,kubernetes,git,linux,communication,leadership,project management,statistics,pandas,numpy,scikit-learn,keras,opencv,computer vision,cloud computing,agile,scrum,api,rest api,database,mongodb,mysql,postgresql"
common_skills = skills_raw.split(",")

st.title("Resume Analyzer & Job Recommender")
st.write("Upload your resume (PDF or DOCX) to get AI-powered job recommendations.")

uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx"])

if uploaded_file is not None:
    if uploaded_file.name.lower().endswith(".pdf"):
        resume_text = extract_text_from_pdf(uploaded_file)
    else:
        resume_text = extract_text_from_docx(uploaded_file)

    cleaned_resume_text = clean_text(resume_text)
    found_skills = [s for s in common_skills if s.lower() in cleaned_resume_text.lower()]

    with st.spinner("Analyzing resume and matching jobs..."):
        resume_embedding = model.encode(cleaned_resume_text, convert_to_tensor=True, device=device)
        job_embeddings = model.encode(jobs_df["description"].tolist(), convert_to_tensor=True, device=device)
        cosine_scores = util.cos_sim(resume_embedding, job_embeddings)[0]

    jobs_df["match_percent"] = (cosine_scores.cpu().numpy() * 100).round(2)
    recommended_jobs = jobs_df.sort_values(by="match_percent", ascending=False).reset_index(drop=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Detected Skills")
        if found_skills:
            st.write(", ".join(found_skills))
        else:
            st.write("No predefined skills matched.")

        st.subheader("Top Job Recommendations")
        for i in range(min(5, len(recommended_jobs))):
            row = recommended_jobs.iloc[i]
            st.write(str(i+1) + ". **" + row["title"] + "** — " + str(row["match_percent"]) + "% match")

    with col2:
        st.subheader("Match Score Chart")
        chart_data = recommended_jobs.set_index("title")["match_percent"]
        st.bar_chart(chart_data)

    st.subheader("Full Ranked List")
    st.dataframe(recommended_jobs[["title", "match_percent"]])
else:
    st.info("Please upload a resume file to get started.")
