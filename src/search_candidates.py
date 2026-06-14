import json
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from docx import Document


def read_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


# Load candidate metadata
df = pd.read_csv("data/candidate_texts.csv")

# Load FAISS index
index = faiss.read_index("data/candidate_index.faiss")

# Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Read job description
job_text = read_docx("data/job_description.docx")

# Embed job description
job_embedding = model.encode(
    [job_text],
    normalize_embeddings=True,
    convert_to_numpy=True,
).astype("float32")

# Search top 10 candidates
scores, indices = index.search(job_embedding, 100)

print("\nTop 10 Candidates:\n")

for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
    print(f"{rank}. {df.iloc[idx]['candidate_id']}  |  Score: {score:.4f}")