"""
natural.py -- make edge-tts sound directed, not read out.

edge-tts is a good voice with a bad director: it escapes SSML, so there is no
<emphasis> or <break>, and each request takes one flat rate/pitch. But it does
return the exact time of every word. With those, the edits a voice director
would ask for can be made on the finished audio:

  direct()          contrast between sentences: the opening a touch faster and
                    higher, the key line slower and lower, then a silence long
                    enough for it to land. Contrast is what reads as intent; a
                    uniform wobble around one setting still sounds uniform.
  spoken()          a whole sentence is ONE request. Only an explicit `|` becomes
                    a "..." the voice phrases around. The old text also put "..."
                    around every *word*, which came out as a stutter:
                    "None of them... are... theoretical."
  emphasize()       *word* gets a real stress accent on the audio: pitch rises
                    and falls over the word, its vowels lengthen, it gets a
                    little louder. Pitch-synchronous (TD-PSOLA), that word only;
                    every other sample is untouched.
  tighten()         edge can pause over a second at "..."; cap inner silences.
  master()          high-pass, small mud cut, presence, light compression, level.
                    No reverb and no voice effects.

References: "I Made My Free AI Voice Sound More Human" (youtu.be/0C7aTwYVmWA,
edge-tts, measured), "Fix Your Intonation" (youtu.be/8aomq8d4MSk, the rise-fall
bell on the stressed word), "Vocal EQ Zones" (youtu.be/pjMCyLsRNig).
Numpy + ffmpeg only.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass, replace

import numpy as np

from .assemble import SR, _speech_mask
from .delivery import _clamp
from .emotion import Line, Script

# ---- direction: (rate %, pitch Hz) on top of the emotion -------------------
OPENING = (+5, +3)
KEY_LINE = (-7, -3)
LONG_LINE = (+4, 0)           # a long set-up moves along, so the short line after it lands
KEY_MAX_WORDS, SETUP_MIN_WORDS, LONG_MIN_WORDS = 5, 9, 18
MIN_LINES_FOR_ARC = 3         # a one- or two-line reply has no opening or closing line
GAP_AFTER_OPENING, GAP_BEFORE_KEY, GAP_AFTER_KEY, GAP_ON_TURN = 0.8, 1.2, 1.6, 1.15
GAP_JITTER = 0.15
GAP_MS = (140, 950)
# Openings in these moods must not be pushed faster and brighter.
QUIET_MOODS = {"sad", "calm", "whisper", "empathetic", "apologetic", "tender", "nostalgic",
               "mysterious", "dramatic", "disappointed", "shy", "embarrassed", "bored"}

# ---- stress accent ---------------------------------------------------------
ACCENT_ST = 2.5               # peak pitch rise, semitones
ACCENT_STRETCH = 1.18         # voiced part of the word only
ACCENT_DB = 2.0
MARGIN_S = 0.03

MAX_INNER_SILENCE_MS = 420

_EMPH_RE = re.compile(r"\*([^*\n]+)\*")


@dataclass
class Word:
    start: float              # seconds into the clip
    end: float
    text: str


# ---- text and direction ----------------------------------------------------

def spoken(line: Line) -> str:
    """The sentence for one request. `|` -> "..."; *stars* stay for accents()."""
    chunks = [c.strip() for c in (line.marked or line.text).split("|") if c.strip()]
    chunks[:-1] = [c.rstrip(",;: ") for c in chunks[:-1]]
    return re.sub(r"\s{2,}", " ", "... ".join(chunks)).strip()


def accents(text: str) -> tuple[str, list[tuple[int, int]]]:
    """'It is *not* small.' -> ('It is not small.', [(6, 9)])."""
    out, spans, pos = "", [], 0
    for m in _EMPH_RE.finditer(text):
        out += text[pos:m.start()]
        spans.append((len(out), len(out) + len(m.group(1))))
        out += m.group(1)
        pos = m.end()
    return (out + text[pos:]).replace("*", ""), spans


def _n_words(line: Line) -> int:
    return len(re.findall(r"[\w']+", line.text))


def _is_key(lines: list[Line], i: int) -> bool:
    """The line the others lead up to: marked by the author, a short line right
    after a long one, or the last statement."""
    line, n = lines[i], _n_words(lines[i])
    if line.text.rstrip().endswith("?"):
        return False
    if _EMPH_RE.search(line.marked or ""):
        return True
    if i and n <= KEY_MAX_WORDS and _n_words(lines[i - 1]) >= SETUP_MIN_WORDS:
        return True
    return i == len(lines) - 1 and len(lines) >= MIN_LINES_FOR_ARC


def _jitter(text: str) -> float:
    h = hashlib.blake2b(b"gap" + text.encode("utf-8"), digest_size=1).digest()
    return 1 + (h[0] / 127.5 - 1) * GAP_JITTER


def direct(script: Script) -> Script:
    """A new Script with contrast between lines. Deterministic: same text, same read."""
    lines = script.lines
    key = [_is_key(lines, i) for i in range(len(lines))]
    out = []
    for i, line in enumerate(lines):
        opening = i == 0 and len(lines) >= MIN_LINES_FOR_ARC and line.emotion not in QUIET_MOODS
        if key[i]:
            rate, pitch = KEY_LINE
        elif opening:
            rate, pitch = OPENING
        elif _n_words(line) >= LONG_MIN_WORDS:
            rate, pitch = LONG_LINE
        else:
            rate, pitch = 0, 0
        p = line.prosody
        gap = p.pause_before_ms
        if i and gap:
            mul = _jitter(line.text)
            if key[i - 1]:
                mul *= GAP_AFTER_KEY
            elif i == 1 and len(lines) >= MIN_LINES_FOR_ARC:
                mul *= GAP_AFTER_OPENING
            if key[i]:
                mul *= GAP_BEFORE_KEY
            if line.emotion != lines[i - 1].emotion:
                mul *= GAP_ON_TURN
            gap = int(min(GAP_MS[1], max(GAP_MS[0], gap * mul)))
        out.append(replace(line, prosody=replace(
            p, rate_pct=_clamp(p.rate_pct + rate, "rate"),
            pitch_hz=_clamp(p.pitch_hz + pitch, "pitch"), pause_before_ms=gap)))
    return Script(out)


def accent_times(text: str, spans: list[tuple[int, int]], words: list[Word]) -> list[tuple[float, float]]:
    """Character spans -> (start, end) seconds, using the engine's word timings."""
    hits: dict[int, tuple[float, float]] = {}
    pos = 0
    for w in words:
        at = text.find(w.text, pos)
        if at < 0:
            continue          # the engine reworded it ("2.7"); other words still match
        pos = at + len(w.text)
        for k, (a, b) in enumerate(spans):
            if at < b and pos > a:
                s, e = hits.get(k, (w.start, w.end))
                hits[k] = (min(s, w.start), max(e, w.end))
    return [hits[k] for k in sorted(hits)]


# ---- audio -----------------------------------------------------------------

def _marks(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pitch marks: (sample positions, local period, voiced?). Each voiced mark is
    aligned to the previous one by correlation, so grains keep their phase."""
    from .features import pitch_track
    f0 = pitch_track(x, sr)
    if f0.size == 0 or not (f0 > 0).any():
        return np.zeros(0, int), np.zeros(0), np.zeros(0, bool)
    med = float(np.median(f0[f0 > 0]))
    voiced = (f0 > med / 1.7) & (f0 < med * 1.7)      # octave slips count as unvoiced
    plain = 0.006 * sr
    pos, per, v = [], [], []
    t = 0
    while t < len(x):
        i = min(len(f0) - 1, max(0, int(round((t / sr - 0.02) / 0.01))))
        on = bool(voiced[i])
        T = sr / f0[i] if on else plain
        pos.append(t); per.append(T); v.append(on)
        nxt = t + int(round(T))
        half, reach = int(T / 2), int(0.15 * T)
        if on and t - half >= 0 and nxt + half + reach < len(x):
            ref = x[t - half:t + half]
            wide = x[nxt - half - reach:nxt + half + reach]
            nxt += int(np.argmax(np.correlate(wide, ref, "valid"))) - reach
        t = max(nxt, t + 1)
    return np.array(pos), np.array(per), np.array(v)


def _bell(n: int, peak: float = 0.4) -> np.ndarray:
    """0 -> 1 -> 0 over n samples, smooth, peaking early in the word."""
    u = np.linspace(0, 1, n)
    warped = np.where(u < peak, u / peak / 2, 0.5 + (u - peak) / (1 - peak) / 2)
    return np.sin(np.pi * warped) ** 2


def accent(x: np.ndarray, sr: int, start: float, end: float, *, semitones: float = ACCENT_ST,
           stretch: float = ACCENT_STRETCH, gain_db: float = ACCENT_DB) -> np.ndarray:
    """x with a stress accent on [start, end] seconds. Audio outside is not altered."""
    a, b = max(0, int((start - MARGIN_S) * sr)), min(len(x), int((end + MARGIN_S) * sr))
    seg = x[a:b].astype(np.float64)
    if len(seg) < int(0.1 * sr):
        return x
    pos, per, voiced = _marks(seg, sr)
    if voiced.sum() < 5:
        return x                                      # whispered / unvoiced: nothing to bend
    n = len(seg)
    bell = _bell(n)
    on = np.interp(np.arange(n), pos, voiced.astype(float))
    speed = 1 + (stretch - 1) * on                    # consonants keep their length
    speed[:int(MARGIN_S * sr)] = speed[-int(MARGIN_S * sr):] = 1.0
    out_at = np.concatenate([[0.0], np.cumsum(speed)[:-1]])   # input sample -> output sample
    n_out = int(out_at[-1]) + 1
    y, w = np.zeros(n_out), np.zeros(n_out)
    t = 0.0
    while t < n_out:
        src = float(np.interp(t, out_at, np.arange(n)))
        k = int(np.argmin(np.abs(pos - src)))
        T = max(2, int(round(per[k])))
        g = np.arange(-T, T)
        i, o = pos[k] + g, int(round(t)) + g
        ok = (i >= 0) & (i < n) & (o >= 0) & (o < n_out)
        win = 0.5 + 0.5 * np.cos(np.pi * g / T)
        y[o[ok]] += seg[i[ok]] * win[ok]
        w[o[ok]] += win[ok]
        ratio = 2 ** (semitones * bell[min(n - 1, int(src))] / 12) if voiced[k] else 1.0
        t += per[k] / ratio
    y /= np.maximum(w, 0.3)
    y *= 10 ** (gain_db * _bell(n_out) / 20)

    # crossfade back into the original at both ends, on the lag where the waves agree
    f = int(0.006 * sr)
    ramp = np.linspace(0, 1, f)
    y[:f] = seg[:f] * (1 - ramp) + y[:f] * ramp
    reach = min(int(per[-1]) if voiced[-1] else 0, n_out - 2 * f)
    lag = 0
    if reach > 0:
        ref = seg[-f:]
        lag = max(range(reach), key=lambda d: float(np.dot(y[n_out - f - d:n_out - d], ref)))
    y = y[:n_out - lag]
    y[-f:] = y[-f:] * (1 - ramp) + seg[-f:] * ramp
    return np.concatenate([x[:a], y.astype(np.float32), x[b:]])


def emphasize(x: np.ndarray, times: list[tuple[float, float]], sr: int = SR, **kw) -> np.ndarray:
    for s, e in sorted(times, reverse=True):          # last first: earlier times stay valid
        x = accent(x, sr, s, e, **kw)
    return x


def tighten(x: np.ndarray, sr: int = SR, max_ms: int = MAX_INNER_SILENCE_MS) -> np.ndarray:
    """Cut every silence INSIDE the clip down to max_ms, from its middle."""
    mask = _speech_mask(x, sr)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return x
    n, keep = int(sr * 0.01), max_ms // 10
    f = int(0.005 * sr)
    parts, last = [], 0
    for i, j in zip(idx[:-1], idx[1:]):
        extra = (j - i - 1) - keep
        if extra <= 0:
            continue
        cut = (i + 1 + keep // 2) * n
        parts.append(x[last:cut])
        last = cut + extra * n
    parts.append(x[last:])
    out = parts[0]
    for p in parts[1:]:
        k = min(f, len(out), len(p))
        r = np.linspace(0, 1, k, dtype=np.float32)
        out = np.concatenate([out[:-k], out[-k:] * (1 - r) + p[:k] * r, p[k:]])
    return out


# Small moves on purpose. 24 kHz audio ends at 12 kHz, so "air" is a shelf at 8.
MASTER_AF = ("highpass=f=70,equalizer=f=300:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1:g=2,"
             "highshelf=f=8000:g=1.5,"
             "acompressor=threshold=-18dB:ratio=1.6:attack=15:release=200:knee=6dB:makeup=1.5dB,"
             "alimiter=limit=0.89:level=disabled")


def master(pcm: bytes, sr: int = SR) -> bytes:
    fmt = ["-f", "s16le", "-ac", "1", "-ar", str(sr)]
    r = subprocess.run(["ffmpeg", "-loglevel", "error", *fmt, "-i", "pipe:0", "-af", MASTER_AF,
                        *fmt, "pipe:1"], input=pcm, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg master failed: {r.stderr.decode(errors='replace')[:200]}")
    return r.stdout


def finish_clip(pcm: bytes, text: str, spans, words: list[Word]) -> bytes:
    """One sentence as edge returned it -> accented and tightened."""
    x = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768
    x = tighten(emphasize(x, accent_times(text, spans, words)))
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
