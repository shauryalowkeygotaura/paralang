"""natural.py: sentence contrast, word stress on the audio, silences. No network."""
import asyncio

import numpy as np

from paralang import natural, say
from paralang.assemble import SR
from paralang.emotion import express
from paralang.features import pitch_track
from paralang.natural import Word

HOOK = ("[serious] There are four rocks in space on a collision course with our planet. "
        "And none of them | are *theoretical*. One of them even has a name.")


def _voice(seconds, hz=140.0):
    """A buzzy vowel: harmonics with a falling spectrum."""
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 20))
    return (x / np.abs(x).max() * 0.4).astype(np.float32)


def _st(x):
    f = pitch_track(x, SR)
    return 12 * np.log2(np.median(f[f > 0]) / 100)


def test_emphasis_does_not_become_a_stutter():
    line = express(HOOK).lines[1]
    said, spans = natural.accents(natural.spoken(line))
    assert said == "And none of them... are theoretical."
    assert [said[a:b] for a, b in spans] == ["theoretical"]


def test_key_line_is_slower_lower_and_followed_by_a_longer_silence():
    s = express(HOOK, wobble=False)
    d = natural.direct(s)
    before, after = s.lines[1].prosody, d.lines[1].prosody
    assert after.rate_pct < before.rate_pct and after.pitch_hz < before.pitch_hz
    assert d.lines[0].prosody.rate_pct > s.lines[0].prosody.rate_pct
    assert d.lines[2].prosody.pause_before_ms > s.lines[2].prosody.pause_before_ms
    assert d.lines[0].prosody.pause_before_ms == 0
    assert [l.text for l in d.lines] == [l.text for l in s.lines]


def test_short_agent_reply_gets_no_narrator_arc():
    s = express("[warm] Hi there, this is Riya. Would four o'clock work?")
    assert [l.prosody.rate_pct for l in natural.direct(s).lines] == [l.prosody.rate_pct for l in s.lines]


def test_sad_opening_is_not_sped_up():
    s = express("[sad] She waited by the door. Nobody came home. The lights went out.")
    assert natural.direct(s).lines[0].prosody.rate_pct <= s.lines[0].prosody.rate_pct


def test_accent_times_picks_the_marked_occurrence():
    text, spans = natural.accents("It is not small, it is *not* fine.")
    words = [Word(i * 0.3, i * 0.3 + 0.25, w)
             for i, w in enumerate("It is not small it is not fine".split())]
    assert natural.accent_times(text, spans, words) == [(6 * 0.3, 6 * 0.3 + 0.25)]


def test_accent_raises_lengthens_and_leaves_the_rest_alone():
    x = _voice(1.5)
    y = natural.accent(x, SR, 0.5, 0.9)
    a = int((0.5 - natural.MARGIN_S) * SR)
    tail = len(x) - int((0.9 + natural.MARGIN_S) * SR)
    assert np.array_equal(y[:a], x[:a]) and np.array_equal(y[-tail:], x[-tail:])
    grew = (len(y) - len(x)) / SR
    assert 0.04 < grew < 0.09                        # 18% of about 0.4 s
    peak = y[int(0.62 * SR):int(0.72 * SR)]
    assert 1.8 < _st(peak) - _st(x) < 3.0
    assert np.abs(np.diff(y)).max() < 1.6 * np.abs(np.diff(x)).max()    # no clicks


def test_accent_skips_noise():
    x = np.random.default_rng(0).normal(0, 0.1, SR).astype(np.float32)
    assert np.array_equal(natural.accent(x, SR, 0.3, 0.6), x)


def test_tighten_caps_inner_silence_only():
    gap = np.zeros(int(SR * 1.2), np.float32)
    short = np.zeros(int(SR * 0.2), np.float32)
    x = np.concatenate([_voice(0.4), gap, _voice(0.4), short, _voice(0.4)])
    y = natural.tighten(x, max_ms=400)
    assert abs((len(x) - len(y)) / SR - 0.8) < 0.04


def test_say_pcm_uses_natural_by_default_and_can_be_turned_off(monkeypatch):
    sent = []

    async def fake(text, voice, kw):
        sent.append((text, voice))
        pcm = (np.concatenate([_voice(0.5)]) * 32767).astype("<i2").tobytes()
        return pcm, [Word(0.1, 0.4, text.split()[-1].strip("."))]

    monkeypatch.setattr(say, "_synth_words", fake)
    monkeypatch.setattr(natural, "master", lambda pcm: b"M" + pcm)
    monkeypatch.setattr(say.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.delenv("PARALANG_EDGE_NATURAL", raising=False)
    out = asyncio.run(say.say_pcm("It is *real*. आपका स्वागत है।", voice="ava"))
    assert out[:1] == b"M"
    assert sent[0] == ("It is real.", "en-US-AvaMultilingualNeural")
    assert sent[1][1] == "hi-IN-SwaraNeural"
    monkeypatch.setenv("PARALANG_EDGE_NATURAL", "0")
    assert asyncio.run(say.say_pcm("It is real."))[:1] != b"M"


def _fake_edge(monkeypatch, fail_times):
    import sys
    import types
    calls = []

    class Communicate:
        def __init__(self, text, voice, **kw):
            calls.append({**kw, "voice": voice})

        async def stream(self):
            if len(calls) <= fail_times:
                raise ConnectionError("dropped")
            yield {"type": "audio", "data": b"mp3"}
            yield {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_000_000, "text": "Hi"}

    async def no_wait(_):
        pass

    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=Communicate))
    monkeypatch.setattr(say.asyncio, "sleep", no_wait)
    monkeypatch.setattr(say.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=b"PCM", stderr=b""))
    return calls


def test_dropped_edge_request_is_retried(monkeypatch):
    calls = _fake_edge(monkeypatch, fail_times=2)
    pcm, words = asyncio.run(say._synth_words("Hi", "v", {"rate": "+5%"}))
    assert pcm == b"PCM" and len(calls) == 3 and calls[0]["rate"] == "+5%"
    assert words == [Word(0.1, 0.3, "Hi")]


def test_edge_gives_up_with_the_reason(monkeypatch):
    import pytest
    _fake_edge(monkeypatch, fail_times=99)
    with pytest.raises(RuntimeError, match="dropped"):
        asyncio.run(say._synth_words("Hi", "v", {}))


def test_multilingual_voice_falls_back_to_its_twin(monkeypatch):
    calls = _fake_edge(monkeypatch, fail_times=2)
    asyncio.run(say._synth_words("Hi", "en-US-AndrewMultilingualNeural", {}))
    assert [c["voice"] for c in calls] == ["en-US-AndrewMultilingualNeural"] * 2 + ["en-US-AndrewNeural"]


def test_dots_inside_a_sentence_do_not_split_it():
    from paralang.emotion import split_sentences as sp
    assert sp("It has a 2.7 percent chance. That is small.") == ["It has a 2.7 percent chance.", "That is small."]
    assert sp("Dr. Rao is free. Come at 4 p.m. today.") == ["Dr. Rao is free.", "Come at 4 p.m. today."]
    assert sp("We close at 6 p.m. Call us before that.") == ["We close at 6 p.m.", "Call us before that."]
    assert sp("See smile.in for more. Wait... what? No. Yes!") == [
        "See smile.in for more.", "Wait...", "what?", "No.", "Yes!"]
    assert sp("नमस्ते जी। Okay. डॉ. राव") [:2] == ["नमस्ते जी।", "Okay."]
