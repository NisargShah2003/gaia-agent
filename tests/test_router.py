import pytest
from src.router import route_question, normalize_question


@pytest.mark.parametrize("question,file_name,category,confidence", [
    ("What is the total sales?", "data.xlsx", "file_table", "high"),
    ("Summarise the attachment", "report.pdf", "file_doc", "high"),
    ("What is in this picture?", "board.png", "file_image", "high"),
    ("What was said?", "voice.mp3", "file_audio", "high"),
    ("What does this code output?", "main.py", "file_code", "high"),
    ("In this video https://www.youtube.com/watch?v=abcdefghijk what colour is it?", None, "youtube", "high"),
    ("Read https://example.com/page and tell me the title", None, "web_url", "high"),
    ("Who wrote the novel Dracula?", None, "web", "low"),
])
def test_routes(question, file_name, category, confidence):
    r = route_question(question, file_name)
    assert (r.category, r.confidence) == (category, confidence)


def test_reversed_question_is_flipped():
    original = "If you understand this sentence, what is the opposite of the word left?"
    flipped, note = normalize_question(original[::-1])
    assert flipped == original and note


def test_normal_question_untouched():
    q = "What is the capital of France?"
    assert normalize_question(q) == (q, None)
