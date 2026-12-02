"""Gradio app for the Hugging Face Space: log in -> run all questions -> review -> submit.

Two buttons on purpose: a run takes 15-25 minutes, and a failed submit should not cost a rerun.
Secrets needed in the Space settings: GEMINI_API_KEY, GROQ_API_KEY, HF_TOKEN (read-only; used to fetch the
attachment files from the gated GAIA dataset, because the course API's /files endpoint is unreliable).
"""
import os

import gradio as gr
import pandas as pd
import requests

from src import config
from src.graph import run_question
from src.runner import run_all
from src.submit import submit_answers


def _agent_code() -> str:
    space_id = os.getenv("SPACE_ID")
    return f"https://huggingface.co/spaces/{space_id}/tree/main" if space_id else "local"


def run_step(profile: gr.OAuthProfile | None):
    if profile is None:
        yield "Please log in with Hugging Face first.", pd.DataFrame(), []
        return
    try:
        questions = requests.get(f"{config.SCORING_API_URL}/questions", timeout=60).json()
    except Exception as e:  # noqa: BLE001
        yield f"Could not fetch the questions: {e}", pd.DataFrame(), []
        return
    for status, rows, answers in run_all(questions, run_question):
        yield status, pd.DataFrame(rows), answers


def submit_step(profile: gr.OAuthProfile | None, answers: list):
    if profile is None:
        return "Please log in with Hugging Face first."
    ok, msg = submit_answers(profile.username, _agent_code(), answers or [])
    return msg


with gr.Blocks() as demo:
    gr.Markdown("# GAIA agent (LangGraph, free stack)\n"
                "1. Log in. 2. **Run all questions** (takes a while; progress shows below). "
                "3. Check the table, then **Submit**.")
    gr.LoginButton()
    answers_state = gr.State([])
    run_btn = gr.Button("1. Run all questions")
    status = gr.Textbox(label="Status", lines=2, interactive=False)
    table = gr.DataFrame(label="Answers", wrap=True)
    submit_btn = gr.Button("2. Submit these answers")
    result = gr.Textbox(label="Submission result", lines=3, interactive=False)
    run_btn.click(run_step, outputs=[status, table, answers_state])
    submit_btn.click(submit_step, inputs=[answers_state], outputs=[result])

if __name__ == "__main__":
    demo.launch()
