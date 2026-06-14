import json
import pandas as pd


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)


def build_candidate_text(candidate):
    parts = []

    # Profile
    profile = candidate.get("profile", {})
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))

    # Skills
    skills = candidate.get("skills", [])
    for skill in skills:
        parts.append(skill.get("name", ""))

    # Career History
    career = candidate.get("career_history", [])
    for job in career:
        parts.append(job.get("title", ""))
        parts.append(job.get("company", ""))
        parts.append(job.get("description", ""))

    # Education
    education = candidate.get("education", [])
    for edu in education:
        parts.append(edu.get("degree", ""))
        parts.append(edu.get("institution", ""))

    # Certifications
    certs = candidate.get("certifications", [])
    for cert in certs:
        if isinstance(cert, dict):
            parts.append(cert.get("name", ""))

    return " ".join(str(p) for p in parts if p)


if __name__ == "__main__":
    df = load_jsonl("data/candidates.jsonl")

    df["candidate_text"] = df.apply(build_candidate_text, axis=1)

    print(df[["candidate_id", "candidate_text"]].head())

    # Save candidate_id and generated text
df[["candidate_id", "candidate_text"]].to_csv(
    "data/candidate_texts.csv",
    index=False
)

print(" Saved to data/candidate_texts.csv")