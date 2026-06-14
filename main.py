# For Offline on terminal want to see output run this file [ python main.py ]

import os
import faiss
import json
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from src.extract_jd import read_job_description, extract_skills
from src.hybrid_rank import (
    load_candidates,
    skill_score,
    experience_score,
    redrob_score,
    final_score,
    explain,
)

# ===========================
# CONFIG
# ===========================

TOP_K = 100
FINAL_TOP = 100

# ===========================
# LOAD DATA
# ===========================

print("Loading candidate metadata...")
candidate_df = pd.read_csv("data/candidate_texts.csv")

print("Loading candidate database...")
candidate_db = load_candidates("data/candidates.jsonl")

print("Loading FAISS index...")
index = faiss.read_index("data/candidate_index.faiss")

print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ===========================
# READ JOB DESCRIPTION
# ===========================

jd_text = read_job_description("data/job_description.docx")
jd_skills = extract_skills(jd_text)

print("\nDetected JD Skills:")
print(sorted(jd_skills))

# ===========================
# EMBED JD
# ===========================

jd_embedding = model.encode(
    [jd_text],
    normalize_embeddings=True,
    convert_to_numpy=True,
).astype("float32")

# ===========================
# SEARCH FAISS
# ===========================

semantic_scores, indices = index.search(jd_embedding, TOP_K)

results = []

for idx, semantic in zip(indices[0], semantic_scores[0]):

    candidate_id = candidate_df.iloc[idx]["candidate_id"]
    candidate = candidate_db[candidate_id]

    skill = skill_score(candidate, jd_skills)
    exp = experience_score(candidate)
    rr = redrob_score(candidate)

    score = final_score(
        semantic=semantic,
        skill=skill,
        experience=exp,
        redrob=rr,
    )

    info = explain(candidate, jd_skills)

    results.append({
        "candidate_id": candidate_id,
        "final_score": score,
        "semantic_score": semantic,
        "skill_score": skill,
        "experience_score": exp,
        "redrob_score": rr,
        "matched_skills": ", ".join(info["matched_skills"]),
    })

# ===========================
# SORT
# ===========================

# ===========================
# SORT RESULTS
# ===========================

results = sorted(
    results,
    key=lambda x: x["final_score"],
    reverse=True
)

top100 = results[:100]

submission_rows = []

for rank, row in enumerate(top100, start=1):
    submission_rows.append({
        "candidate_id": row["candidate_id"],
        "rank": rank,
        "score": round(float(row["final_score"]), 6),
        "reasoning": (
            f"Strong semantic match with the job description. "
            f"Matched skills: {row['matched_skills'] if row['matched_skills'] else 'N/A'}. "
            f"Good overall hybrid ranking score."
        )
    })

import os
import pandas as pd

os.makedirs("output", exist_ok=True)

submission_df = pd.DataFrame(
    submission_rows,
    columns=["candidate_id", "rank", "score", "reasoning"]
)

submission_df.to_csv(
    "output/final_submission.csv",
    index=False,
    encoding="utf-8"
)

print("✅ Submission saved to output/final_submission.csv")

# ===========================
# PRINT
# ===========================

print("\n" + "=" * 80)
print("TOP 10 RECOMMENDED CANDIDATES")
print("=" * 80)

for i, r in enumerate(top100, start=1):
    print(f"""
Rank: {i}
Candidate ID : {r['candidate_id']}
Final Score  : {r['final_score']:.4f}
Semantic     : {r['semantic_score']:.4f}
Skill Score  : {r['skill_score']:.4f}
Experience   : {r['experience_score']:.4f}
Redrob       : {r['redrob_score']:.4f}
Matched Skills : {r['matched_skills']}
""")

# ===========================
# SAVE
# ===========================

os.makedirs("output", exist_ok=True)

pd.DataFrame(top100).to_csv(
    "output/final_ranked_candidates.csv",
    index=False
)

print(" Results saved to output/final_ranked_candidates.csv")