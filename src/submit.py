"""Submit answers to the course scoring API. Shared by app.py (Space) and scripts/submit.py (local)."""
from __future__ import annotations

import requests

from . import config


def submit_answers(username: str, agent_code: str, answers: list[dict]) -> tuple[bool, str]:
    """POST {"username", "agent_code", "answers": [{"task_id", "submitted_answer"}]} to /submit.
    Returns (ok, human-readable message). Never raises."""
    if not username or not username.strip():
        return False, "A Hugging Face username is required."
    if not answers:
        return False, "There are no answers to submit."
    payload = {"username": username.strip(), "agent_code": agent_code,
               "answers": [{"task_id": a["task_id"], "submitted_answer": str(a["submitted_answer"])} for a in answers]}
    try:
        resp = requests.post(f"{config.SCORING_API_URL}/submit", json=payload, timeout=120)
    except requests.RequestException as e:
        return False, f"Could not reach the scoring API: {e}"
    if resp.status_code != 200:
        return False, f"Submit failed (HTTP {resp.status_code}): {resp.text[:300]}"
    try:
        d = resp.json()
    except ValueError:
        return False, f"Unexpected reply from the scoring API: {resp.text[:300]}"
    return True, (f"Score: {d.get('score')}% ({d.get('correct_count')}/{d.get('total_attempted')} correct). "
                  f"{d.get('message', '')}").strip()
