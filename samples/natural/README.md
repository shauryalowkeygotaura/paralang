# Natural mode for edge-tts (2026-12-26)

Listen in pairs: `*_plain.wav` is the old render, `*_natural.wav` the new default.

| Pair | Voice |
|---|---|
| `hook_ava_*`, `agent_ava_*` | Ava (English) |
| `hook_NeerjaNeural_*`, `agent_NeerjaNeural_*` | Neerja (Indian English) |
| `hindi_swara_*` | Swara (Hindi) |
| `hook_andrew_natural`, `agent_andrew_natural` | Andrew (no plain pair: Microsoft dropped those requests) |

Hook script, one render each (pitch range in semitones, WER from Whisper):

| Voice | Mode | WER | Pitch range | Mean pause | Length |
|---|---|---|---|---|---|
| Ava | plain | 0.044 | 9.3 | 0.95 s | 33.2 s |
| Ava | natural | 0.000 | 10.0 | 0.72 s | 29.6 s |
| Neerja | plain | 0.044 | 13.2 | 1.22 s | 38.9 s |
| Neerja | natural | 0.029 | 13.6 | 0.62 s | 30.1 s |
| Andrew | natural | 0.000 | 14.0 | 0.61 s | 27.8 s |

Part of the WER gain is the "2.7 percent" sentence-split fix, which helps every engine.
These are proxies; no listening test has been run.
