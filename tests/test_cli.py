"""The commands as a stranger runs them: no keys, a Windows code page, wrong input. No network."""
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GROQ_", "DEEPGRAM_", "FISH_", "PARALANG_", "PYTHONUTF8"))}
    env |= {"PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(ROOT)}      # what Windows uses when output goes to a file
    return subprocess.run([sys.executable, "-m", *args], cwd=cwd, env=env, capture_output=True, timeout=60)


@pytest.fixture
def wav(tmp_path):
    with wave.open(str(tmp_path / "c.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x01" * 16000)
    return "c.wav"


@pytest.mark.parametrize("fmt", ["ssml", "elevenlabs", "openai", "gemini", "fish"])
def test_hindi_payload_can_be_redirected_to_a_file(tmp_path, fmt):
    r = run("paralang.say", "[warm] नमस्ते जी।", "--format", fmt, cwd=tmp_path)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    assert "नमस्ते" in r.stdout.decode("utf-8")


def test_offline_prints_a_hindi_transcript(tmp_path, wav):
    r = run("paralang.adapters.offline", wav, "--text", "नमस्ते", cwd=tmp_path)
    assert r.returncode == 0 and "नमस्ते" in r.stdout.decode("utf-8")


def test_offline_makes_the_output_folder(tmp_path, wav):
    r = run("paralang.adapters.offline", wav, "--out", "new folder/turns.jsonl", cwd=tmp_path)
    assert r.returncode == 0 and (tmp_path / "new folder" / "turns.jsonl").stat().st_size


@pytest.mark.parametrize("args, says", [
    (("paralang.say", "Hi there.", "--engine", "orpheus"), "GROQ_API_KEY"),
    (("paralang.say", "   ", "--engine", "orpheus"), "nothing speakable"),
    (("paralang.say", "Hi there.", "--engine", "aura", "-v", "nobody"), "not an Aura voice"),
    (("paralang.markup", "missing.txt"), "missing.txt"),
    (("paralang.markup", "a.txt"), "GROQ_API_KEY"),
])
def test_wrong_use_gets_one_line_not_a_traceback(tmp_path, args, says):
    (tmp_path / "a.txt").write_text("Hello there.", encoding="utf-8")
    r = run(*args, cwd=tmp_path)
    err = r.stderr.decode(errors="replace")
    assert r.returncode != 0 and says in err and "Traceback" not in err
    assert "doppler" not in err.lower()             # the author's own secrets setup means nothing to a stranger


def test_fallback_voice_without_ffmpeg_says_what_is_missing(monkeypatch):
    import asyncio
    import types

    from paralang import say

    class Communicate:
        def __init__(self, *a, **k):
            pass

        async def stream(self):
            yield {"type": "audio", "data": b"mp3"}

    def no_program(*a, **k):
        raise FileNotFoundError(2, "The system cannot find the file specified")
    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=Communicate))
    monkeypatch.setattr(say.subprocess, "run", no_program)
    with pytest.raises(RuntimeError, match="ffmpeg not found"):
        asyncio.run(say._synth("Hi.", say.DEFAULT_VOICE, {}))
