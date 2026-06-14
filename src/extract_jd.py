from docx import Document

# Expand this list as needed
KNOWN_SKILLS = {
    "python", "java", "c++", "sql",
    "machine learning", "deep learning",
    "llm", "rag", "nlp",
    "tensorflow", "pytorch",
    "fastapi", "flask",
    "docker", "kubernetes",
    "aws", "azure", "gcp",
    "git", "linux",
    "spark", "hadoop",
    "mongodb", "postgresql",
    "redis", "pandas", "numpy"
}


def read_job_description(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_skills(job_text):
    text = job_text.lower()

    found = set()

    for skill in KNOWN_SKILLS:
        if skill in text:
            found.add(skill)

    return found


if __name__ == "__main__":
    jd = read_job_description("data/job_description.docx")

    skills = extract_skills(jd)

    print("Detected Skills:")
    print(skills)