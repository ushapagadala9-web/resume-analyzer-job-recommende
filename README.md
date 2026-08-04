# Resume Analyzer & Job Recommender

An AI-powered project that analyzes resumes and recommends matching job roles using GPU-accelerated semantic similarity matching.

## Overview

This project extracts text from an uploaded resume (PDF or DOCX), processes it, and compares it against a set of job descriptions using transformer-based embeddings. It then ranks jobs by relevance and visualizes the match scores.

## Tech Stack

- **Python**
- **PyTorch** (GPU/CUDA accelerated)
- **Sentence Transformers** (`all-MiniLM-L6-v2`) for semantic embeddings
- **PyPDF2** / **python-docx** for resume text extraction
- **Pandas** for data handling
- **Matplotlib** for visualization
- **Google Colab** (T4 GPU runtime)

## How It Works

1. Checks GPU availability (CUDA)
2. Installs and loads required libraries
3. Uploads and extracts text from a resume (PDF/DOCX)
4. Cleans and preprocesses the extracted text
5. Loads a job dataset (sample set of job titles + descriptions)
6. Generates embeddings for the resume and job descriptions using a transformer model on GPU
7. Computes cosine similarity between resume and job embeddings
8. Ranks and recommends the top matching jobs
9. Visualizes match scores with a bar chart
10. Generates a final summary report with detected skills and top recommendations

## How to Run

1. Open the notebook in [Google Colab](https://colab.research.google.com/)
2. Go to **Runtime → Change runtime type → GPU (T4)**
3. Run each cell in order (top to bottom)
4. When prompted, upload your resume (PDF or DOCX)
5. View your personalized job recommendations, match score chart, and summary report

## Sample Output

- Detected skills from resume
- Ranked list of job matches with percentage scores
- Bar chart visualization of match scores
- Final summary report with improvement suggestions

## Future Improvements

- Support for larger, real-world job datasets (CSV upload)
- Advanced skill extraction using NLP (spaCy NER)
- Export analysis report as PDF
- Web app deployment (Streamlit)

## Author

Pagadala Usha Sri
