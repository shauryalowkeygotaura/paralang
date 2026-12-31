"""Auto-markup: the word guard and the tidy pass (no network)."""
import io
import json
import urllib.error

from paralang import markup


def test_words_ignore_marks_but_catch_changes():
    a = "There are four rocks. None are theoretical."
    assert markup._words("[serious] There are four rocks. None are | *theoretical*.") == markup._words(a)
    assert markup._words("[serious] There are five rocks. None are theoretical.") != markup._words(a)


def test_tidy_drops_useless_beats_and_newlines():
    out = markup.tidy("[serious] Line one.|\n[dramatic] Not | theoretical.| Next |[calm] x.")
    assert out == "[serious] Line one. [dramatic] Not | theoretical. Next [calm] x."


def test_tidy_restores_swallowed_space_but_not_decimals():
    assert markup.tidy("That sounds small.It is not. A 2.7 percent chance.") == \
        "That sounds small. It is not. A 2.7 percent chance."


def test_annotate_keeps_paragraph_unmarked_when_words_change(monkeypatch):
    monkeypatch.setattr(markup, "_call", lambda para, key: "[serious] Totally different words.")
    assert markup.annotate("Four rocks are coming.", key="x") == "Four rocks are coming."


def test_annotate_uses_marked_text_when_words_match(monkeypatch):
    monkeypatch.setattr(markup, "_call", lambda para, key: "[dramatic] Four rocks are | *coming*, | but not today.")
    assert markup.annotate("Four rocks are coming, but not today.", key="x") == \
        "[dramatic] Four rocks are *coming*, | but not today."


def test_beats_inside_a_phrase_are_dropped():
    f = markup.phrase_beats
    assert f("she was | *one* old painting") == "she was *one* old painting"
    assert f("valued | at a *hundred* million") == "valued at a *hundred* million"
    assert f("Later, | Napoleon hung her. Every year, | they came.") == "Later, Napoleon hung her. Every year, they came."
    assert f("When the truth landed, | it shut. Then they told the police, | who came.") == \
        "When the truth landed, it shut. Then they told the police, | who came."
    assert f("Then they told the police, | who arrested him") == "Then they told the police, | who arrested him"
    assert f("He was very sure | but he was wrong") == "He was very sure | but he was wrong"


KEY_NAMES = ("GROQ_API_KEYS", "GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4")


def _groq(monkeypatch, answer):
    """A fake Groq: `answer(key)` gives the reply's text or raises. Returns (keys used, seconds slept)."""
    used, slept, now = [], [], [1000.0]
    for n in KEY_NAMES:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(markup, "_cooling", {}, raising=False)
    monkeypatch.setattr(markup.time, "monotonic", lambda: now[0])

    def sleep(s):
        slept.append(s)
        now[0] += s
    monkeypatch.setattr(markup.time, "sleep", sleep)

    def urlopen(req, timeout):
        key = req.headers["Authorization"].split()[1]
        used.append(key)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": answer(key)}}]}).encode())
    monkeypatch.setattr(markup.urllib.request, "urlopen", urlopen)
    return used, slept


def _spent(retry_after):
    return urllib.error.HTTPError("u", 429, "rate", {"retry-after": str(retry_after)}, io.BytesIO(b""))


def test_annotate_moves_to_the_next_key_when_one_is_spent(monkeypatch):
    def answer(key):
        if key == "k1":
            raise _spent(3600)
        return "[serious] Four rocks are coming."
    used, slept = _groq(monkeypatch, answer)
    monkeypatch.setenv("GROQ_API_KEYS", "k1,k2")
    assert markup.annotate("Four rocks are coming.") == "[serious] Four rocks are coming."
    assert slept == [] and used[-1] == "k2"


def test_annotate_does_not_sit_out_a_spent_daily_quota(monkeypatch):
    def answer(key):
        raise _spent(3600)
    used, slept = _groq(monkeypatch, answer)
    text = "\n\n".join(f"Paragraph number {i}." for i in range(20))
    assert markup.annotate(text, key="k1") == text
    assert slept == [] and len(used) == len(markup.MODELS)


def test_annotate_waits_out_a_short_window(monkeypatch):
    calls = []

    def answer(key):
        calls.append(key)
        if len(calls) <= len(markup.MODELS):
            raise _spent(4)
        return "[serious] Four rocks are coming."
    _, slept = _groq(monkeypatch, answer)
    assert markup.annotate("Four rocks are coming.", key="k1") == "[serious] Four rocks are coming."
    assert slept == [4]


def test_annotate_gives_up_when_groq_cannot_be_reached(monkeypatch):
    def answer(key):
        raise urllib.error.URLError("no network")
    used, _ = _groq(monkeypatch, answer)
    text = "\n\n".join(f"Paragraph number {i}." for i in range(20))
    assert markup.annotate(text, key="k1") == text
    assert len(used) <= 2 * len(markup.MODELS)
