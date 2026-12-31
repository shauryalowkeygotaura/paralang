# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

- edge-tts "natural" mode, on by default for `--engine edge` (`PARALANG_EDGE_NATURAL=0` reverts): contrast between lines, a real stress accent on `*words*` from the engine's word timings, capped inner silences, light mastering, sentences rendered in parallel
- Fixed: `*emphasis*` on edge no longer inserts "..." around the word
- Fixed (all engines): `*emphasis*` no longer adds a pause on both sides of the word; `markup.annotate` drops beats the LLM puts inside a phrase ("she was | one old painting")
- Fixed (all engines): "2.7 percent", "Dr. Rao" and "4 p.m. today" are no longer split into two sentences
- Fixed: dropped edge-tts requests are retried; Multilingual voices fall back to their standard twin
- Short edge voice names: `-v ava|andrew|emma|brian|neerja|neerja-expressive|prabhat|swara|madhur`
- Fixed: `markup.annotate` uses every Groq key in the environment and returns the rest unmarked when the quota is spent or Groq is unreachable; it used to wait out every paragraph on one key
- Fixed: when Groq's quota runs out during a batch Orpheus render, the whole script is read in the fallback voice; it used to change voice halfway
- Fixed: the commands print UTF-8, so Hindi output can be redirected to a file on Windows; a missing key, a wrong voice or an unreadable file gives one line instead of a traceback; `paralang-offline --out` makes the folder

## [0.1.0] - 2026-11-06

First tagged release. Recent work:

- Samples: Hindi voice A/B clips and Orpheus default mix
- Sound bank: extra breath/sigh/yawn prompts (all 10 sounds now covered in both voices); cue docs and listening set
- sounds: narrow the onomatopoeia gate (no nested quantifiers, real words rejected)
- Fish-style free-form cues on every engine: direction resolver, 20 new emotions, sound bank, Fish engine
- Add MIT license and README
- Expressive mode: one-take stitching, emotion endings, direction stripping, bench
- Orpheus: skip keys whose org lacks terms instead of failing
- emotion_for: agitated always maps to calm, even when rushed ties it
- v0.3 #13: agent self-check + weekly tuning proposals
- v0.3 #12: local live-call feed for a supervisor view
- v0.3 #11: cue-triggered playbooks (JSON rules -> one-turn [coach: ...] note, once per call)
- v0.3 #10: emotion-arc report per call + weekly roll-up (moments paired with the agent's prior line)
- v0.3 #8: laughs, sighs, breaths (conservative heuristics)
- v0.3 #7: voicemail / IVR / hold-music detection
- v0.3 #2: end-of-turn telemetry (smart-turn v3 decides, paralang measures)
