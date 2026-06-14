from docx import Document

def read_docx(file_path):
    doc = Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

if __name__ == "__main__":
    jd = read_docx("data/job_description.docx")

    print("=" * 50)
    print("JOB DESCRIPTION")
    print("=" * 50)
    print(jd)