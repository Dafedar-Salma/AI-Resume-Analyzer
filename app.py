from flask import Flask, render_template, request
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():

    file = request.files['resume']
    job_desc = request.form['job_desc']

    try:
        pdf = PdfReader(file)
    except Exception:
        return "Please upload a valid PDF file."

    resume_text = ""

    for page in pdf.pages:
        text = page.extract_text()

        if text:
            resume_text += text

    skills = [
        "python",
        "java",
        "html",
        "css",
        "javascript",
        "react",
        "nodejs",
        "sql",
        "mysql",
        "mongodb",
        "flask",
        "django",
        "git",
        "github",
        "aws",
        "docker",
        "machine learning",
        "data analysis"
    ]

    resume_lower = resume_text.lower()
    job_lower = job_desc.lower()

    matched_skills = []
    missing_skills = []

    for skill in skills:

        if skill in job_lower:

            if skill in resume_lower:
                matched_skills.append(skill)

            else:
                missing_skills.append(skill)

    if len(resume_text.strip()) == 0:
        return """
        <h2>Error</h2>
        <p>No text could be extracted from the PDF.</p>
        <p>Try another PDF or export your resume again from Microsoft Word.</p>
        """

    documents = [resume_text, job_desc]

    tfidf = TfidfVectorizer()

    matrix = tfidf.fit_transform(documents)

    score = cosine_similarity(matrix)[0][1]

    match = round(score * 100, 2)

    ats_score = min(match + (len(matched_skills) * 5), 100)

    return f"""
    <html>
    <body>

    <h1>AI Resume Analyzer</h1>

    <h2>Resume Analysis Result</h2>

    <h3>Resume Text Length: {len(resume_text)} characters</h3>

    <h3>Match Score: {match}%</h3>

    <h3>ATS Score: {ats_score}%</h3>

    <h3>Matched Skills:</h3>
    <p>{', '.join(matched_skills) if matched_skills else 'No matched skills found'}</p>

    <h3>Missing Skills:</h3>
    <p>{', '.join(missing_skills) if missing_skills else 'No missing skills found'}</p>

    </body>
    </html>
    """

if __name__ == '__main__':
    app.run(debug=True)