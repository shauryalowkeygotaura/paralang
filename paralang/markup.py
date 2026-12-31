"""
markup.py -- add [emotion] / `|` beat / `*emphasis*` marks to plain text with
an LLM, so a 2,900-word script does not have to be tagged by hand.

    from paralang.markup import annotate
    marked = annotate(script_text)            # GROQ_API_KEY(S) in the environment
    say_wav(marked, "out.wav", engine="orpheus")

    python -m paralang.markup script.txt > script.marked.txt

THE GUARD: a model asked to "add tags" will sometimes also "improve" the words.
A voiceover must say exactly what was written, so every paragraph is checked:
strip the marks from the reply and the words must equal the input's words. A
paragraph that fails is returned UNMARKED (plain text still speaks fine)
rather than with words the author never wrote.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from .emotion import EMOTIONS, _TAG_RE, clean

URL = "https://api.groq.com/openai/v1/chat/completions"
# Tried in order; a retired (404), throttled (429) or failing model moves on.
MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")

PROMPT = """You mark up a voiceover script for a narrator. Return the SAME text with marks added. Never change, add, remove or reorder a single word or punctuation mark.

Marks:
- [emotion] before a sentence where the delivery should change. Allowed: {emotions}. Use few; most sentences inherit the previous one.
- | (a beat) where a human narrator would hold for a moment. Only right after a comma, or right before "but" or "because". At most one per paragraph, on the line that deserves weight; none is fine. Never inside a phrase: not "she was | one old painting", not "valued | at a million".
- *word* around the one word that carries a line's punch. Rare: at most one per 3 sentences.
- An emotion may carry an intensity word or a delivery tone, like a voice director would write: [slightly sad], [very excited], [angry][shouting], [calm][soft tone], [whispering]. Tones: whispering, soft tone, shouting, slowly, in a hurry tone.
- A sound where a person would actually make one, placed where it happens: [laughing], [chuckling], [sighing], [gasping], [breath]. Only when the text implies it (a joke, relief, shock, a hard admission). At most one per 4 sentences; none is fine.

Choose emotions that fit the story, not the punctuation: danger, stakes and reveals are serious or dramatic, never excited or cheerful. Keep the text on one line, exactly as given apart from the marks. Start the text with an [emotion]. Output only the marked text, no explanation.

Example input:
Scientists once gave it a real chance of hitting us. They were wrong about the date, but not about the size.
Example output:
[serious] Scientists once gave it a real chance of hitting us. [dramatic] They were wrong about the date, | but not about the *size*.

Text:
{text}"""


def _words(text: str) -> list[str]:
    plain = clean(_TAG_RE.sub(" ", text))
    return re.findall(r"[a-z0-9']+", plain.lower())


def tidy(marked: str) -> str:
    """Drop marks that do nothing and normalise spacing.

    A beat at a sentence end duplicates the sentence gap the planner already
    adds, so it is removed; so are line breaks the model invents inside a
    paragraph, and `|` glued to a word."""
    t = re.sub(r"\s*\n\s*", " ", marked)
    t = re.sub(r"\s*\|\s*(?=[.!?…,;:]|$|\[)", " ", t)  # beat before punctuation/end/tag
    t = re.sub(r"([.!?…])\s*\|", r"\1", t)  # beat right after a sentence end
    t = re.sub(r"\s*\|\s*", " | ", t)
    # Restore a space the model swallowed ("small.It"); a digit after the dot
    # ("2.7") is a decimal and is left alone.
    t = re.sub(r"([.!?])(?=[A-Z\[])", r"\1 ", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


BEAT_MIN_WORDS = 4       # words in the sentence before the beat
_PHRASE_EDGE_RE = re.compile(r"[,;:\u2014\u2013-]\s*$")
_BEAT_BEFORE_RE = re.compile(r"\s*[*\[]?(?:but|because|until|unless|except|yet)\b", re.IGNORECASE)


def phrase_beats(marked: str) -> str:
    """Drop the model's beats that fall inside a phrase. It is told not to put
    them there and does anyway ("she was | one old painting", "valued | at a
    hundred million dollars"), which sounds like the voice losing its place. A
    beat stays after a comma-like mark or before a turn (but, because...).
    It also needs a few words before it (a hold after "Later," or "Every year,"
    drags) and only the last one in a paragraph stays: the payoff.
    Only for LLM marks: a beat an author typed is always honoured."""
    pieces = marked.split("|")
    good = [i for i in range(1, len(pieces))
            if (_PHRASE_EDGE_RE.search(pieces[i - 1]) or _BEAT_BEFORE_RE.match(pieces[i]))
            and len(_words(re.split(r"[.!?…]\s", " ".join(pieces[:i]))[-1])) >= BEAT_MIN_WORDS]
    out = pieces[0]
    for i, p in enumerate(pieces[1:], 1):
        out = out.rstrip() + (" | " if i in good[-1:] else " ") + p.lstrip()
    return out


MAX_WAIT_S = 10.0        # longest wait for one quota window; a spent daily quota says "an hour"
MAX_WAITS = 6            # waits in one script, then the rest is spoken unmarked
_cooling: dict[tuple[str, str], float] = {}     # (key, model) -> monotonic time it is usable again


def _call(paragraph: str, key: str) -> str | None:
    """One reply from the first model that gives one, or None. Never sleeps: a model
    out of quota is noted in _cooling and skipped until its window opens."""
    body = {"messages": [{"role": "user", "content": PROMPT.format(
                emotions=", ".join(EMOTIONS), text=paragraph)}],
            "temperature": 0.2}
    asked = unreachable = 0
    for model in MODELS:
        if _cooling.get((key, model), 0) > time.monotonic():
            continue
        asked += 1
        payload = dict(body, model=model,
                       max_tokens=min(4000, len(paragraph) // 2 + 900),
                       **({"reasoning_effort": "low"} if model.startswith("openai/") else {}))
        req = urllib.request.Request(URL, data=json.dumps(payload).encode(), method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "paralang/0.2"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise RuntimeError(f"Groq rejected the key (HTTP {e.code})") from None
            if e.code == 429:
                _cooling[key, model] = time.monotonic() + float(e.headers.get("retry-after") or 6)
            continue
        except json.JSONDecodeError:
            continue
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            unreachable += 1
            continue
        out = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        if out.strip():
            return out.strip()
    if asked and unreachable == asked:
        raise ConnectionError("Groq unreachable")
    return None


def _ask(paragraph: str, keys: list[str]) -> str | None:
    """_call with each key in turn. Rejected keys are taken out of `keys`."""
    for key in list(keys):
        try:
            reply = _call(paragraph, key)
        except RuntimeError:
            if len(keys) == 1:
                raise
            keys.remove(key)
            continue
        if reply:
            return reply
    return None


def annotate(text: str, key: str | None = None) -> str:
    """Return `text` with pacing marks. Paragraph by paragraph; any paragraph
    whose words came back changed is kept unmarked (see THE GUARD above).
    Without `key`, every Groq key in the environment is used (same names as
    orpheus.py). When all of them are out of quota for long, or Groq cannot be
    reached, the rest of the text comes back unmarked instead of waiting."""
    from .orpheus import _Pool
    keys = [key] if key else _Pool.keys()
    if not keys:
        raise RuntimeError("no Groq key: set GROQ_API_KEY")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    out: list[str] = []
    waits = lost = 0
    for n, para in enumerate(paras):
        good, tries = None, 0
        while tries < 2 and not good:   # sampling is not deterministic: one more try if the words drifted
            try:
                marked = _ask(para, keys)
            except ConnectionError:
                lost += 1
                if lost < 2:
                    continue
                print(f"[paralang.markup] Groq unreachable: {len(paras) - n} paragraph(s) left unmarked", file=sys.stderr)
                return "\n\n".join(out + paras[n:])
            wait = min(_cooling.get((k, m), 0) for k in keys for m in MODELS) - time.monotonic()
            if not marked and wait > 0:            # nobody answered and everybody is out of quota
                if wait > MAX_WAIT_S or waits >= MAX_WAITS:
                    print(f"[paralang.markup] Groq quota spent: {len(paras) - n} paragraph(s) left unmarked", file=sys.stderr)
                    return "\n\n".join(out + paras[n:])
                waits += 1
                time.sleep(wait)
                continue
            tries += 1
            if marked and _words(marked) == _words(para):
                good = tidy(phrase_beats(marked))
        if good:
            out.append(good)
        else:
            print(f"[paralang.markup] kept unmarked (words changed or no reply): {para[:60]!r}",
                  file=sys.stderr)
            out.append(para)
    return "\n\n".join(out)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit("usage: python -m paralang.markup <file.txt | -> ")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")     # a redirect on Windows is cp1252: Hindi would crash it
    try:
        text = sys.stdin.buffer.read().decode("utf-8") if argv[0] == "-" else open(argv[0], encoding="utf-8").read()
        print(annotate(text))
    except (RuntimeError, ValueError, OSError) as e:      # no key, no such file, not UTF-8
        raise SystemExit(f"paralang.markup: {e}") from None


if __name__ == "__main__":
    main()
