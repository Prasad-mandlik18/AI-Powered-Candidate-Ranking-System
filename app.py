# For Online  want to see output run this file [ streamlit run app.py ]

import faiss
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from src.extract_jd import read_job_description, extract_skills
from src.hybrid_rank import (
    load_candidates,
    skill_score,
    experience_score,
    redrob_score,
    final_score,
)

st.set_page_config(
    page_title="AI Recruiter",
    layout="wide"
)

st.title(" AI-Powered Candidate Ranking System")

# -------------------------
# Load resources
# -------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_index():
    return faiss.read_index("data/candidate_index.faiss")

@st.cache_data
def load_candidate_texts():
    return pd.read_csv("data/candidate_texts.csv")

@st.cache_data
def load_candidate_db():
    return load_candidates("data/candidates.jsonl")


model = load_model()
index = load_index()
candidate_df = load_candidate_texts()
candidate_db = load_candidate_db()

# -------------------------
# Read JD
# -------------------------
jd_text = read_job_description("data/job_description.docx")
jd_skills = extract_skills(jd_text)

st.subheader(" Job Description")
st.text_area(
    "Input JD",
    jd_text,
    height=250,
    disabled=True
)

st.subheader(" Extracted Skills")
st.write(sorted(jd_skills))

# -------------------------
# Search button
# -------------------------
if st.button(" Find Best Candidates"):

    with st.spinner("Searching 100,000 candidates..."):

        jd_embedding = model.encode(
            [jd_text],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        semantic_scores, indices = index.search(
            jd_embedding,
            100
        )

        rows = []

        for idx, semantic in zip(
            indices[0],
            semantic_scores[0]
        ):

            candidate_id = candidate_df.iloc[idx]["candidate_id"]
            candidate = candidate_db[candidate_id]

            skill = skill_score(candidate, jd_skills)
            exp = experience_score(candidate)
            rr = redrob_score(candidate)

            final = final_score(
                semantic,
                skill,
                exp,
                rr
            )

            matched = sorted(
                set(
                    s["name"].lower()
                    for s in candidate.get("skills", [])
                ).intersection(jd_skills)
            )

            headline = candidate.get(
                "profile",
                {}
            ).get(
                "headline",
                ""
            )

            rows.append({
                "Candidate ID": candidate_id,
                "Headline": headline,
                "Final Score": round(final, 4),
                "Semantic": round(float(semantic), 4),
                "Skill": round(skill, 4),
                "Experience": round(exp, 4),
                "Redrob": round(rr, 4),
                "Matched Skills": ", ".join(matched)
            })

        result_df = (
            pd.DataFrame(rows)
            .sort_values(
                by="Final Score",
                ascending=False
            )
            .head(100)
        )

    st.success("Top candidates found!")

    st.subheader(" Top 100 Ranked Candidates")

    st.dataframe(
        result_df,
        use_container_width=True
    )

    st.download_button(
        " Download Results CSV",
        result_df.to_csv(index=False),
        file_name="final_ranked_candidates.csv",
        mime="text/csv"
    )