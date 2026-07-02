from agentdesk.util import extract_json


def test_extracts_json_wrapped_in_prose():
    text = 'Sure, here you go:\n```json\n["a", "b"]\n```\nHope that helps.'
    assert extract_json(text, default=[]) == ["a", "b"]


def test_extracts_object():
    assert extract_json('{"supported": true}', default={}) == {"supported": True}


def test_falls_back_on_invalid_json():
    assert extract_json("no json here", default=["fallback"]) == ["fallback"]
