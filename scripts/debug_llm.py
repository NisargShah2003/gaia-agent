"""Show the RAW response of one model, so you can see finishReason / token usage.

    python -m scripts.debug_llm gemini-3.5-flash-lite
"""
import sys

import requests

from src import config

model = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
r = requests.post(
    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    headers={"x-goog-api-key": config.GEMINI_API_KEY},
    json={
        "contents": [{"role": "user", "parts": [{"text": 'Reply as JSON: {"final_answer": "<2+2>"}'}]}],
        "generationConfig": {"maxOutputTokens": 4096, "responseMimeType": "application/json"},
    },
    timeout=60,
)
print("HTTP", r.status_code)
print(r.text[:1500])
