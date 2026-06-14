import json
import pandas as pd

# Load original candidate data
candidates = []
with open("data/candidates.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        candidates.append(json.loads(line))

candidate_map = {
    c["candidate_id"]: c
    for c in candidates
}


def get_skill_names(candidate):
    return {
        skill.get("name", "").lower()
        for skill in candidate.get("skills", [])
    }


def experience_years(candidate):
    """
    Approximate total experience.
    Uses profile if available.
    """
    profile = candidate.get("profile", {})
    return float(profile.get("total_experience_years", 0) or 0)


def hybrid_score(candidate, semantic_score, required_skills):
    skills = get_skill_names(candidate)

    matched = len(skills.intersection(required_skills))
    skill_score = matched / max(len(required_skills), 1)

    exp = experience_years(candidate)
    exp_score = min(exp / 8.0, 1.0)  # 8 years target

    redrob = candidate.get("redrob_signals", {})
    profile_score = redrob.get("profile_completeness_score", 0) / 100

    final_score = (
        0.50 * semantic_score +
        0.25 * skill_score +
        0.15 * exp_score +
        0.10 * profile_score
    )

    return final_score