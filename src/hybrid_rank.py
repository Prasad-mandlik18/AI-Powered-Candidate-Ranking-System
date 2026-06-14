import json


def load_candidates(path="data/candidates.jsonl"):
    candidates = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            candidates[c["candidate_id"]] = c

    return candidates


def candidate_skills(candidate):
    skills = set()

    for s in candidate.get("skills", []):
        name = s.get("name", "").strip().lower()
        if name:
            skills.add(name)

    return skills


def skill_score(candidate, jd_skills):
    if not jd_skills:
        return 0.0

    matched = candidate_skills(candidate).intersection(jd_skills)

    return len(matched) / len(jd_skills)


def experience_score(candidate):
    """
    Simple proxy:
    Number of jobs in career history.
    """
    history = candidate.get("career_history", [])

    return min(len(history) / 8.0, 1.0)


def redrob_score(candidate):

    signals = candidate.get("redrob_signals", {})

    return (
        signals.get("profile_completeness_score", 0)
        / 100.0
    )


def final_score(
    semantic,
    skill,
    experience,
    redrob
):
    return (
        0.45 * semantic +
        0.25 * skill +
        0.20 * experience +
        0.10 * redrob
    )


def explain(candidate, jd_skills):

    matched = sorted(
        candidate_skills(candidate).intersection(jd_skills)
    )

    return {
        "matched_skills": matched,
        "num_matched": len(matched),
        "career_entries": len(candidate.get("career_history", [])),
        "profile_completeness": candidate.get(
            "redrob_signals", {}
        ).get("profile_completeness_score", 0),
    }