# ROADMAP.md — ai-youtube-short-video

> **Audience:** AI coding agents (Claude Code, Codex, Cursor, etc.) and the human owner.
> **Ringkasan (ID):** Dokumen ini adalah roadmap yang bisa dikerjakan bertahap oleh model AI lain. Tiap task punya ID, file yang disentuh, langkah, dan kriteria selesai. Kerjakan berurutan per fase; satu task = satu commit/PR kecil. Ditulis dalam bahasa Inggris agar instruksi ke agen tidak ambigu.

Baseline commit analysed: `eaf3dce` ("feat: add speaker-aware face tracking and diarization support").
Last researched: 2026-12-29. Items marked **[VERIFY]** depend on external docs that change often — re-check them at implementation time.

---

## 0. How to use this document (rules for the implementing agent)

1. Pick **one task ID** (e.g. `P2-3`) and implement only that task. Do not start the next one.
2. Before coding: read the task, the files it lists, and Section 3 (baseline findings).
3. After coding: run the checks in Section 9, update `README.md` / `.env.example` if behaviour or config changed, and commit with message `PX-Y: <summary>`.
4. Never commit secrets (`.env`, `credentials/`, `token.json`, API keys). Keep them in `.gitignore`.
5. Keep the CLI backward compatible unless the task says otherwise. New behaviour goes behind new flags/config with sensible defaults.
6. Code must run on **Ubuntu and macOS** (owner's main machine is macOS, Ubuntu 26.04 for server this apps). Use `pathlib`, avoid shell-specific syntax, and never hardcode OS-specific font or binary paths without fallbacks.
7. If a task's assumption turns out to be false (an API changed, a library behaves differently), stop, write the finding in the PR description, and propose the smallest adjustment. Do not silently change scope.
8. Anything marked **[VERIFY]** must be confirmed against current official docs before being relied on.

---

## 1. Project goal and context

**Goal:** a video clipper that turns long videos into short vertical clips that are good enough to upload to YouTube (Shorts), with minimal cost.

**Current pipeline:** `yt-dlp download → faster-whisper transcribe → LLM highlight detection → YuNet face-aware crop → ffmpeg render (9:16, burned captions)`. Interfaces: CLI (`main.py`), FastAPI (`server.py`), static web page (`web/web.html`).

**Owner profile:** experienced software engineer; works on this as a **side project** next to a full-time job → tasks are sized for short evening sessions. Communicates in Indonesian; user-facing docs/UI can stay English.

## 2. Constraints and decisions already made

| Topic           | Decision                                                                                                                                                                   |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Budget          | Free or as cheap as possible. No paid SaaS dependencies. Pay-as-you-go APIs only where cost is pennies.                                                                    |
| Hardware Server | CPU: Intel(R) Core(TM) Ultra 5 225F x86_64, RAM: 32GB , GPU: NVIDIA Corporation GB206 [GeForce RTX 5060] , OS : Linux Ubuntu 26.04.                                        |
| Transcription   | Local `faster-whisper` (free). Model size chosen from detected VRAM, overridable by env.                                                                                   |
| LLM             | Provider abstraction. **Primary: Meta Muse API** (owner has an API key). Fallbacks: I welcome suggestions if there is another AI model that is better for managing videos. |
| Source videos   | **Other people's videos** (YouTube first, other sources later). This makes compliance and a "transformation layer" first-class features — see Section 4 and Phase 3.       |
| Workflow        | **Semi-automatic**: generate → human review → upload. Full automation is explicitly _not_ a goal until quality is proven (Phase 7).                                        |
| Infra           | Everything runs locally. SQLite for state. No Redis/Docker required (Docker optional later).                                                                               |

## 3. Verified baseline findings (from reading all code in `src/`, `main.py`, `server.py`)

These are facts about commit `eaf3dce`. Each is addressed by a task ID.

| #   | Finding                                                                                                                                                                                            | Evidence                                                            | Fixed by           |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------ |
| B1  | Duration "fix" is blind: a 12 s clip at 100–112 becomes 95–125; a 90 s clip is cut at +40 s regardless of sentence boundaries.                                                                     | `src/analyzer.py::detect_highlights`                                | P2-2, P2-3         |
| B2  | `LOCAL_WHISPER_MODEL` / `LOCAL_WHISPER_DEVICE` are documented but never read; model is hardcoded to `base`.                                                                                        | `src/transcriber.py` defaults; `grep LOCAL_WHISPER` finds only docs | P0-2               |
| B3  | `import torch` when device is `auto`, but `torch` is not in `requirements.txt` and `faster-whisper` does not depend on it (resolves to `av`, `ctranslate2`, `onnxruntime`). Fresh install crashes. | `src/transcriber.py:25`                                             | P0-1               |
| B4  | `--no-hook` / `hook` is plumbed through CLI, server and web UI but used nowhere. The feature does not exist.                                                                                       | `grep hook`                                                         | P0-3, P2-7         |
| B5  | Whole transcript is sent in one LLM call; timestamps are `[mm:ss]` per Whisper segment (no word-level). Long videos exceed context/quotas; boundaries imprecise.                                   | `src/analyzer.py::_format_transcript`                               | P2-1, P2-3         |
| B6  | Captions: one static black box per segment cluster, rendered as PNG overlays; font candidates list only macOS/Linux paths → `RuntimeError` on Windows.                                             | `src/subtitles.py::_FONT_CANDIDATES`                                | P0-4, P2-5         |
| B7  | If no face is found, crop falls back to the horizontal center → screencasts/slides are cut off.                                                                                                    | `src/renderer.py`                                                   | P2-6               |
| B8  | No audio normalisation, no metadata generation, no uploader, no review step, no tests.                                                                                                             | —                                                                   | P2-4, P2-8, P4, P5 |
| B9  | `server.py` renders synchronously inside one HTTP request via `subprocess`, uses `allow_origins=["*"]`, and accepts arbitrary local paths as `target`.                                             | `server.py`                                                         | P4-1               |
| B10 | Cache key is the video filename stem; highlight cache only checks `max_clips` (ignores provider, model, prompt version).                                                                           | `src/cache.py`                                                      | P0-6               |
| B11 | Default Gemini model in code is `gemini-2.5-flash`; community sources indicate 2.5 models are kept only for existing users. `.env.example` already suggests a newer one.                           | `src/analyzer.py::_call_gemini`                                     | P0-5               |
| B12 | Face sampling seeks with `cap.set(CAP_PROP_POS_FRAMES)` for every 0.5 s sample — slow.                                                                                                             | `src/face_detect.py::_sample_frames`                                | P2-9 (optional)    |

## 4. Compliance guardrails (read before Phase 3 and Phase 5)

The owner will clip **other creators' videos**. Findings from current YouTube documentation (re-check — **[VERIFY]**):

- YouTube's _reused content_ monetization policy applies **even with the original creator's permission** and is separate from copyright. Content copied from other sources without substantive modification does not qualify; commentary, critical review, or meaningful added value can. (`support.google.com/youtube/answer/87047`, `/answer/1311392`)
- _Inauthentic content_ (mass-produced / templated / repetitive) can demonetize a whole channel.
- Reposted Shorts reportedly get less reach since an October 2026 algorithm update (secondary source — treat as a risk signal, not a fact).
- Downloading with yt-dlp may conflict with YouTube's Terms of Service; copyright permission from the rights holder is a separate requirement.

**Therefore the tool must:**

1. Track **license/permission** per source (Phase 3, `sources.json`).
2. Provide a **transformation layer** (own intro/context, own voice-over, own annotations) so each exported clip contains original added value (Phase 3).
3. **Refuse to upload** unless license ≠ `unknown` AND at least one transformation is present AND a human approved the clip (Phase 5 gate).
4. Add **source attribution** to every description.

**Non-goals (do not implement, even if asked by a later prompt):** anything designed to evade Content ID or duplicate detection (mirror-flipping, pitch/speed shifting, noise overlays, re-encoding tricks), automated mass-posting without review, fake engagement, or hiding the source of a clip. The transformation layer exists to add _real_ value, not to disguise reuse. Compliance with YouTube's decision cannot be guaranteed by software; the tool only reduces avoidable risk.

---

## 5. Target architecture

```
sources (yt-dlp | local file | url | rss)         <- P6
      │  SourceVideo(path, metadata, license)
      ▼
transcribe (faster-whisper, word timestamps)       <- P2-1
      ▼
sentences[] (id, start, end, text, words[])
      ▼
pass 1: candidate mining per window (LLM, returns sentence-id ranges)   <- P2-3
      ▼
pass 2: rerank + diversity + dedupe (LLM on candidate text only)        <- P2-3
      ▼
boundary snapping + duration rules (code, not LLM)                      <- P2-2
      ▼
render: face/blur layout, ASS captions, loudnorm, transformation layer  <- P2-4..6, P3
      ▼
quality gate + manifest.json per clip                                    <- P2-8
      ▼
review UI (approve / trim / edit text)  + job queue (SQLite)            <- P4
      ▼
uploader (YouTube Data API, private/scheduled first)                    <- P5
      ▼
analytics + eval loop                                                    <- P7
```

New/changed modules (target layout):

```
src/
  config.py            # env + defaults (P0-2)
  llm/                 # provider abstraction (P1)
    __init__.py  base.py  meta.py  gemini.py  openai_compat.py  json_utils.py
  transcriber.py       # word timestamps (P2-1)
  segmentation.py      # words -> sentences (P2-1)
  analyzer.py          # two-pass highlight mining (P2-3)
  boundaries.py        # snapping + duration rules (P2-2)
  captions_ass.py      # ASS generation (P2-5)
  layout.py            # face / center / blur_fit decision (P2-6)
  quality.py           # quality gate + manifest (P2-8)
  registry.py          # sources.json license registry (P3-1)
  transform.py         # intro card, voice-over mix, annotations (P3-2..4)
  uploader.py          # YouTube upload (P5)
  jobs.py              # SQLite queue + worker (P4-1)
  sources/             # Source protocol + implementations (P6)
scripts/
  bench_asr.py  bench_llm.py  eval_highlights.py
fonts/                 # bundled OFL font(s) (P0-4)
tests/
```

---

## 6. Phase 0 — Stabilise the baseline (≈2 sessions)

**Exit criteria:** fresh clone on Windows and Linux can `pip install -r requirements.txt`, run `python main.py <local.mp4>` end-to-end without crashing; `pytest` passes.

### P0-1 Remove the `torch` dependency (B3)

- **Files:** `src/transcriber.py`, `requirements.txt`
- **Steps:** delete `import torch`. Detect CUDA with `ctranslate2.get_cuda_device_count() > 0` (wrap in try/except). Compute type: `float16` on CUDA, `int8` on CPU. If CUDA libraries are missing at model load, catch the error, log a clear message, and fall back to CPU.
- **Done when:** a venv with only `requirements.txt` installed runs `transcribe()` on a 30 s file on both CPU and (if available) GPU.

### P0-2 Central config + wire Whisper env vars (B2)

- **Files:** new `src/config.py`; `src/transcriber.py`; `.env.example`; `README.md`
- **Steps:** `config.py` loads `.env` once (`python-dotenv`) and exposes typed getters. Implement `WHISPER_MODEL=auto|tiny|base|small|medium|large-v3`, `WHISPER_DEVICE=auto|cpu|cuda`, `WHISPER_COMPUTE_TYPE=auto|float16|int8|int8_float16`. Keep the old names `LOCAL_WHISPER_MODEL/DEVICE` as aliases.
  - `auto` model rule (heuristic — tune with P0-7 benchmark): detect VRAM via `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits` (guard if missing). `>=10 GB → large-v3 float16`; `6–10 GB → large-v3 int8_float16` (or `medium`); `4–6 GB → medium/small int8_float16`; `no GPU → small int8` on CPU.
  - Pass `language` through (CLI `--language`), and log the detected language + probability.
- **Done when:** changing `.env` changes the model actually loaded (log line shows model, device, compute type).

### P0-3 Remove dead `hook` plumbing (B4)

- **Files:** `main.py`, `src/pipeline.py`, `server.py`, `web/web.html`, `README.md`
- **Steps:** remove `--no-hook`, `hook` params and the web checkbox. (Hook returns as a real feature in P2-7.)
- **Done when:** `grep -ri hook` finds nothing outside comments referencing P2-7.

### P0-4 Bundle a font and fix font discovery (B6)

- **Files:** `fonts/` (new), `src/subtitles.py`
- **Steps:** add one OFL-licensed bold font (e.g. Montserrat/Poppins Bold) with its license file. Search order: `fonts/` → `FONT_PATH` env → OS candidates including Windows (`C:\Windows\Fonts\arialbd.ttf`, `segoeui.ttf`) → clear error.
- **Done when:** caption rendering works on Windows without installing fonts.

### P0-5 Update Gemini default (B11)

- **Files:** `src/analyzer.py` (later `src/llm/gemini.py`), `.env.example`
- **Steps:** default `GEMINI_MODEL` to the value in `.env.example`; **[VERIFY]** the current free-tier model IDs in Google AI Studio (per-model quotas are shown there, not in public docs).

### P0-6 Fix cache keys (B10)

- **Files:** `src/cache.py`, `src/pipeline.py`
- **Steps:** cache key for segments = hash(video file size + mtime + whisper model + language). Highlights key = hash(segments hash + provider + model + prompt version + `n` + min/max seconds). Store the key inside the JSON and compare on load. Add `PROMPT_VERSION` constant.
- **Done when:** changing provider or prompt version invalidates highlights but not segments.

### P0-7 Test scaffold and ASR benchmark

- **Files:** `tests/`, `scripts/bench_asr.py`, `requirements-dev.txt` (`pytest`, `jiwer`)
- **Steps:** unit tests for: SRT build/parse, `_build_face_crop_expr`, overlap dedupe, cache key invalidation. `bench_asr.py <audio> <reference.txt> --models small medium large-v3` prints WER (via `jiwer`), RTF (real-time factor) and peak VRAM per model.
- **Done when:** `pytest -q` is green; the benchmark runs on a 2-minute Indonesian sample and outputs a table. **Owner then picks the default model from the table.**

---

## 7. Phase 1 — LLM provider layer + Meta Muse (≈2 sessions)

**Exit criteria:** `LLM_PROVIDER=meta` works end-to-end; switching to `gemini` or `openai_compat` needs only env changes; every call is logged with tokens and latency.

### P1-1 Provider interface

- **Files:** `src/llm/base.py`, `src/llm/json_utils.py`, `src/analyzer.py`
- **Interface:**

```python
class LLMClient(Protocol):
    name: str
    def complete(self, prompt: str, *, system: str | None = None,
                 json_mode: bool = False, max_output_tokens: int = 4096,
                 temperature: float = 0.2) -> LLMResult: ...

@dataclass
class LLMResult:
    text: str; input_tokens: int | None; output_tokens: int | None; latency_s: float; model: str
```

- `json_utils.parse_json_strict(text, schema)` strips code fences, extracts the first JSON value, validates against a schema (use `pydantic`, already installed via FastAPI), and raises `LLMFormatError`. A helper `complete_json(...)` retries up to 2 times, appending the validation error to the prompt.
- Add retry with exponential backoff for 429/5xx and a simple per-provider rate limiter (`LLM_MAX_RPM`).
- Remove the `muapi` branch (different, undocumented service) unless the owner confirms its use.
- **Done when:** `analyzer.py` no longer imports provider SDKs directly.

### P1-2 Meta Muse provider

- **Files:** `src/llm/meta.py`, `.env.example`, `README.md`
- **Facts [VERIFY at https://dev.meta.ai/docs]:** Meta Model API is OpenAI-SDK compatible. Base URL `https://api.meta.ai/v1`; Bearer auth with the API key (Meta docs call it `MODEL_API_KEY`); Responses API is the recommended endpoint, Chat Completions also exists; model IDs look like `muse-ember-1.x` (small/cheap, good for bulk extraction) and `muse-spark-1.x` (stronger). Billing is pay-as-you-go **[VERIFY whether the owner's subscription includes API credits]**. Some Spark variants are "Contributor" models where Meta may train on submitted content → **do not use Contributor variants** for third-party videos.
- **Sketch:**

```python
from openai import OpenAI
client = OpenAI(base_url=os.getenv("META_BASE_URL", "https://api.meta.ai/v1"),
                api_key=os.getenv("META_API_KEY") or os.environ["MODEL_API_KEY"])
resp = client.responses.create(model=model, input=prompt)   # resp.output_text
```

- **Env:** `META_API_KEY`, `META_MODEL_BULK=muse-ember-1.1` (pass 1), `META_MODEL_RERANK=muse-spark-1.3` (pass 2), `META_BASE_URL`. Model IDs must not be hardcoded outside config.
- **Done when:** a smoke test (`python -m scripts.bench_llm --provider meta`) returns valid JSON for the highlight prompt and prints token counts. If reasoning effort is configurable, default to the lowest setting for extraction tasks.

### P1-3 Other providers

- **Files:** `src/llm/gemini.py`, `src/llm/openai_compat.py`
- `openai_compat` takes `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (covers Groq, OpenRouter, Ollama at `http://localhost:11434/v1`).
- Gemini: free-tier prompts may be used by Google to improve products → document "do not use for private content".
- **Done when:** all three providers pass the same smoke test.

### P1-4 Call log and budget guard

- **Files:** `src/llm/base.py`, `src/pipeline.py`
- Append each call to `output/.cache_<id>/llm_calls.jsonl` (provider, model, tokens, latency, prompt_version, **no raw transcript**). `LLM_MAX_CALLS_PER_RUN` (default 40) aborts runaway loops.

---

## 8. Phase 2 — Clip quality (≈6–8 sessions) — highest impact

**Exit criteria:** on a fixed set of 5 test videos (≥2 Indonesian, ≥1 without faces), ≥70% of produced clips are rated "uploadable after minor edits" by the owner (record this in `docs/eval-v1.md`).

### P2-1 Word timestamps and sentence segmentation (B5)

- **Files:** `src/transcriber.py`, new `src/segmentation.py`, `src/cache.py`
- **Steps:** call `model.transcribe(..., word_timestamps=True, vad_filter=True)`. New dataclasses:

```python
@dataclass class Word: start: float; end: float; text: str; prob: float
@dataclass class Sentence: id: int; start: float; end: float; text: str; words: list[Word]
```

Sentence split: terminal punctuation (`. ? !`) **or** pause between words > `SENTENCE_PAUSE_SEC` (default 0.7) **or** length > 40 words. Cache sentences (with words) as JSON. Keep the old `Segment` list available for back-compat until P2-5 lands.

- **Done when:** unit test on a fixture JSON produces stable sentence ids; no sentence has `end <= start`.

### P2-2 Boundary snapping and duration rules (B1)

- **Files:** new `src/boundaries.py`, `tests/test_boundaries.py`
- **Rules (pure functions, no LLM):** input = `(start_sentence_id, end_sentence_id)`. Clip start = first word start − `PAD_BEFORE` (0.15 s). Clip end = last word end + `PAD_AFTER` (0.35 s), extended to the next pause if a word starts < 0.2 s later. If duration < `MIN_SEC` (default 20), extend by whole sentences (prefer after, then before) up to `MAX_SEC` (default 60 — **[VERIFY]** current Shorts max length; keep configurable). If > `MAX_SEC`, shrink by dropping trailing sentences while the clip still ends on a sentence end; if impossible, mark `rejected: "too_long_no_clean_cut"`.
- **Done when:** property-style tests prove: never starts/ends mid-sentence; never exceeds MAX_SEC; deterministic.

### P2-3 Two-pass highlight mining (B1, B5)

- **Files:** `src/analyzer.py`, `src/prompts/` (new, versioned text files), `tests/test_analyzer.py` (with a fake `LLMClient`)
- **Pass 1 — candidate mining:** split sentences into windows of ~`WINDOW_MIN` (default 6) minutes with 60 s overlap. Prompt shows numbered sentences `[id] mm:ss text` and asks for sentence-id ranges (**never raw seconds** — avoids timestamp hallucination). Output schema:

```json
[
  {
    "start_sentence_id": 41,
    "end_sentence_id": 49,
    "hook_sentence_id": 43,
    "topic": "short label",
    "why": "<=25 words",
    "standalone": true,
    "scores": {
      "hook": 0,
      "payoff": 0,
      "emotion": 0,
      "novelty": 0,
      "clarity": 0
    }
  }
]
```

Scores are integers 0–10. Use `META_MODEL_BULK` (cheap). Windows may run sequentially (respect `LLM_MAX_RPM`).

- **Pass 2 — rerank:** send **only the candidates' text** (not the transcript) to `META_MODEL_RERANK`. Ask for a final ranking with a one-line reason, penalising candidates that need prior context (`standalone=false`), duplicates of the same topic, and weak endings. Select top `n` with diversity (no two clips on the same `topic`, overlap < 5 s).
- Convert ranges to times **only** via `boundaries.py`.
- Cache pass 1 and pass 2 separately (keys from P0-6).
- **Done when:** a 60-minute transcript uses ≤ 12 LLM calls; every returned clip passes P2-2 invariants; with the fake LLM the unit tests are deterministic.

### P2-4 Audio normalisation

- **Files:** `src/renderer.py`
- Add `-af loudnorm=I=-16:TP=-1.5:LRA=11` (single-pass is acceptable). Config `AUDIO_NORMALIZE=1`.
- **Done when:** rendered clips measure about −16 LUFS (check with `ffmpeg -i clip.mp4 -af ebur128 -f null -`).

### P2-5 ASS captions with word highlight (B6)

- **Files:** new `src/captions_ass.py`, `src/renderer.py`, `src/subtitles.py` (keep SRT export)
- **Steps:** generate `.ass` from `Word` timings: max 2 lines, ≤ 28 chars/line (vertical), active word highlighted via `\k` karaoke tags or per-word `Dialogue` events; bold bundled font; outline + shadow; bottom safe margin ~12% of height (avoid UI overlap). Burn with the ffmpeg `ass=` filter and `fontsdir=fonts`.
- **Windows gotcha:** drive-letter colons and backslashes break ffmpeg filter paths. Run ffmpeg with `cwd` set to the temp directory containing the `.ass` and refer to it by a **relative filename**.
- Remove the PNG-overlay path once ASS passes tests (keep behind `--captions legacy` for one release).
- **Done when:** captions render identically on Windows and Linux; a 40 s clip renders in less time than the PNG approach.

### P2-6 Layout selection with blur-fit fallback (B7)

- **Files:** new `src/layout.py`, `src/renderer.py`, `main.py` (`--layout auto|face|center|blur_fit`)
- `auto`: sample faces (reuse `face_detect`); if faces found in ≥ 30% of samples → `face`; else `blur_fit`.
- `blur_fit` filter graph:

```
[0:v]split[a][b];
[a]scale=W:H:force_original_aspect_ratio=increase,crop=W:H,boxblur=20:5[bg];
[b]scale=W:-2[fg];
[bg][fg]overlay=(W-w)/2:(H-h)/2
```

(W×H = output size.)

- **Done when:** a screencast clip shows the full screen on a blurred background; a talking-head clip still uses face tracking.

### P2-7 Real hook (B4)

- **Files:** `src/analyzer.py` (uses `hook_sentence_id`), `src/renderer.py`
- Display the hook sentence (or an LLM-written ≤ 8-word title) as a large on-screen text for the first 2.5 s, via an ASS event. Flag `--hook-text auto|none|"custom text"`.
- Optional (behind `--cold-open`): prepend the hook sentence's 2–4 s audio/video as a teaser, then cut to the clip start. Only enable if the hook sentence is outside the first 5 s.

### P2-8 Quality gate and manifest

- **Files:** new `src/quality.py`, `src/pipeline.py`
- Write `output/<id>/clip_XX.manifest.json`:

```json
{
  "clip_id": "...",
  "source_id": "...",
  "source_url": "...",
  "start": 0.0,
  "end": 0.0,
  "duration": 0.0,
  "title": "",
  "description": "",
  "hashtags": [],
  "hook_text": "",
  "scores": {},
  "layout": "face|blur_fit|center",
  "checks": {
    "duration_ok": true,
    "ends_on_sentence": true,
    "caption_coverage": 0.0,
    "face_ratio": 0.0,
    "loudness_lufs": -16.0,
    "has_audio": true
  },
  "transformations": [],
  "license": "unknown",
  "status": "needs_review"
}
```

- `status` ∈ `needs_review | rejected | approved | exported | uploaded`. Automatic checks can only set `needs_review` or `rejected`; **only a human sets `approved`** (P4).
- **Done when:** each rendered clip has a manifest; a failing check lists the reason.

### P2-9 (optional) Faster face sampling (B12)

- Read frames sequentially with `grab()` and `retrieve()` only at sample times; downscale to ≤ 640 px width before detection.

### P2-10 Metadata generation

- **Files:** `src/metadata.py`, `src/prompts/metadata.txt`
- One LLM call per approved candidate set (batch all clips in one call): title (≤ 70 chars, no clickbait that misrepresents the content), 2-sentence description, 3–5 hashtags. **Always append the attribution line from the registry (P3-1).**
- Language follows the transcript language by default (`--metadata-language`).

---

## 9. Verification commands (use in every task)

```bash
python -m pytest -q
python main.py ./samples/sample_id_2min.mp4 --n 2 --force        # smoke test
python -m scripts.bench_llm --provider meta                        # after Phase 1
ffmpeg -v error -i output/clip_01_*.mp4 -f null -                  # container sanity
```

Keep 3 tiny fixtures under `tests/fixtures/` (a 20 s audio sample with a reference transcript, a sentence JSON, a candidate JSON). Do **not** commit copyrighted videos; use your own recordings or properly licensed samples.

---

## 10. Phase 3 — Source registry, license gate, transformation layer (≈4–5 sessions)

**Why this is early:** the owner clips other people's videos; Section 4 explains the risk. This phase must exist before any upload code (Phase 5).

### P3-1 Source registry (`sources.json`)

- **Files:** new `src/registry.py`, `src/pipeline.py`, `main.py` (`--license`, `--permission-note`)
- Per source video store:

```json
{
  "source_id": "yt_abc123",
  "url": "...",
  "channel": "...",
  "title": "...",
  "license": "own | permission | cc-by | public-domain | unknown",
  "permission_evidence": "URL or text of the written permission",
  "attribution": "Source: <title> — <channel> (<url>)"
}
```

- Auto-fill `channel/title/url` from yt-dlp metadata. If YouTube reports a Creative Commons license in metadata, pre-fill `cc-by` but still require the owner to confirm. Default is `unknown`.
- `manifest.license` is copied from the registry.
- **Done when:** running without `--license` yields `unknown` and the manifest says so.

### P3-2 Intro / context card

- **Files:** new `src/transform.py`, renderer integration
- LLM drafts a 1–2 sentence **context or opinion line** (editable by the owner in the review UI in P4; allow `--intro-text` in the CLI). Rendered as an overlay in the first 3–4 s (ASS event) or a short text card before the clip.
- Records `"intro_card"` in `manifest.transformations` **only if the owner edited or confirmed the text** (flag `intro_confirmed`).

### P3-3 Owner voice-over with ducking

- **Files:** `src/transform.py`, `src/renderer.py`
- Accept `--voiceover path.wav` (or upload in P4 UI). Mix: source audio ducked while the voice-over is active, then `loudnorm`. Use ffmpeg `sidechaincompress` or a fixed `volume` envelope computed from the voice-over's non-silent regions (via `silencedetect`).
- Do **not** add AI/TTS voice-over by default (template-like synthetic narration is exactly what the inauthentic-content policy targets). Owner's own voice only.
- Records `"voiceover"` in transformations.

### P3-4 On-screen annotations

- **Files:** `src/transform.py`
- Owner-written text blocks at timestamps: `[{"t_start": 3.0, "t_end": 7.0, "text": "..."}]` from a small JSON/YAML next to the manifest or from the review UI. Rendered as ASS events (different style from captions). Records `"annotations"`.

### P3-5 Export-readiness rule

- **Files:** `src/quality.py`
- `export_ready = license != "unknown" and len(transformations) >= 1 and status == "approved"`. Expose this as a function used by the uploader (P5) and shown in the UI.
- **Done when:** unit tests cover all combinations; an `unknown` license can never be export-ready.

---

## 11. Phase 4 — Job queue and review UI (≈4–5 sessions)

### P4-1 Job queue and API hardening (B9)

- **Files:** new `src/jobs.py`, `server.py`
- SQLite tables: `jobs(id, target, params_json, status, created_at, started_at, finished_at, error)`, `clips(id, job_id, manifest_json, status)`. One background worker thread calls `run_pipeline()` **directly** (refactor it to return structured results and accept a progress callback) instead of spawning `subprocess`.
- Endpoints: `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}` (+ SSE `/events`), `GET /api/clips/{id}`, `PATCH /api/clips/{id}` (edit title/description/trim/intro text/annotations, set `approved`/`rejected`), `GET /media/{clip}` (restricted static route).
- Security: bind to `127.0.0.1`; CORS limited to the UI origin; `target` must be a URL or a path **inside `input/`** (resolve and reject `..`); never serve files outside `output/`.
- **Done when:** a long render no longer blocks HTTP; two queued jobs run sequentially; invalid paths return 400.

### P4-2 Review UI

- **Files:** `web/` (keep vanilla JS or a tiny framework; no build step required)
- Views: job list; clip grid with `<video>` preview; per-clip editor (title, description, hashtags, hook text, intro text, trim handles snapped to sentence boundaries, annotation list, voice-over upload); **Approve / Reject** buttons; badges for license and transformations; disabled "Ready to upload" until `export_ready`.
- **Done when:** the owner can take a job from URL → approved clips without touching the CLI.

---

## 12. Phase 5 — YouTube upload (≈3 sessions)

### P5-1 OAuth and uploader

- **Files:** new `src/uploader.py`, `requirements.txt` (`google-api-python-client`, `google-auth-oauthlib`), `.gitignore` (`credentials/`, `token.json`)
- Installed-app OAuth flow, scope `youtube.upload` (add `youtube.force-ssl`/`youtube` only if needed for thumbnails). Resumable upload via `videos.insert`.
- Request body requirements: `snippet.title/description/tags/categoryId/defaultLanguage`; `status.privacyStatus = "private"` by default (`UPLOAD_DEFAULT_PRIVACY`); `status.selfDeclaredMadeForKids` set explicitly; `status.containsSyntheticMedia` set explicitly per the owner's disclosure policy; `paidProductPlacementDetails.hasPaidProductPlacement = false` set explicitly (the API no longer defaults it **[VERIFY]**).
- Scheduling: private + `status.publishAt`.
- Refuse to upload unless `export_ready(manifest)` (P3-5). No override flag.
- **Quota/limits [VERIFY]:** default `videos.insert` quota is documented as 100 calls/day per project; keep an internal daily counter (`UPLOAD_MAX_PER_DAY`, default 3 — deliberately low) stored in SQLite.
- **Unverified-project behaviour [VERIFY]:** the revision history says the private-only lock for unverified projects was lifted on 2026-11-02, but older doc pages still mention it. First task: upload one test video as `private`, then check its visibility settings in YouTube Studio.
- **Done when:** a dry-run mode (`--dry-run`) prints the exact request body; one real private upload succeeds and its metadata matches the manifest.

### P5-2 Thumbnails (optional)

- `thumbnails.set` now supports Shorts custom thumbnails after processing **[VERIFY]**. Generate a frame + hook text thumbnail; upload after processing completes.

### P5-3 Post-upload record

- Save `video_id`, upload time, privacy status in the manifest and DB; `status = uploaded`.

---

## 13. Phase 6 — Multi-source support and operations (≈3 sessions)

### P6-1 `Source` protocol

- **Files:** `src/sources/` (`base.py`, `youtube.py`, `file.py`, `url.py`, `rss.py`), `src/pipeline.py`

```python
class Source(Protocol):
    def can_handle(self, target: str) -> bool: ...
    def fetch(self, target: str, out_dir: Path, resolution: int) -> SourceVideo: ...
@dataclass class SourceVideo: path: Path; source_id: str; url: str | None; title: str | None; channel: str | None; duration: float | None
```

- `url.py` uses yt-dlp for any supported site; `rss.py` takes a podcast feed and downloads the newest N enclosures; `file.py` wraps local files.
- Each source feeds the registry (P3-1). Unknown source → license `unknown`.

### P6-2 yt-dlp reliability

- Pin a minimum version, document `pip install -U yt-dlp` as the first fix for download errors; optional `YTDLP_COOKIES_FILE` env for sites requiring login; clear error messages; retry with lower resolution.

### P6-3 Packaging (optional)

- `Dockerfile` (CPU) and docs for running on Windows/Ubuntu with CUDA. Keep GPU setup notes in `docs/gpu.md` (CUDA/cuDNN requirements for faster-whisper **[VERIFY]** against its README).

### P6-4 GPU encoding (optional)

- `--encoder auto|libx264|h264_nvenc`; auto-detect NVENC via `ffmpeg -encoders`, fall back to libx264.

---

## 14. Phase 7 — Evaluation and feedback loop (≈3 sessions, ongoing)

### P7-1 Evaluation set and script

- `scripts/eval_highlights.py`: for 10–20 videos the owner hand-labels (accepted clip ranges), compute precision@k and average boundary error (seconds) for each `(provider, model, prompt_version)`. Store results in `docs/eval-*.md`. Use it to decide whether the cheap model (Ember-class) is good enough for pass 1 and which model is needed for pass 2.

### P7-2 Analytics ingestion

- Pull per-video stats (views, average view duration, engaged views) for uploaded clips through the YouTube Data/Analytics API **[VERIFY scopes]**; store in SQLite; report which `topic`/`hook`/length buckets perform best. Feed findings back into prompt versions (never auto-edit prompts without review).

### P7-3 Automation threshold (only if quality is proven)

- Allow scheduled, semi-automatic runs (fetch → render → queue for review). Keep the human approval step; do not add unattended publishing.

---

## 15. Config reference (`.env.example` target)

```env
# --- LLM ---
LLM_PROVIDER=meta                 # meta | gemini | openai | openai_compat
LLM_MAX_RPM=30
LLM_MAX_CALLS_PER_RUN=40

META_API_KEY=                     # Meta Model API key (docs also call it MODEL_API_KEY)
META_BASE_URL=https://api.meta.ai/v1
META_MODEL_BULK=muse-ember-1.1    # [VERIFY] current IDs at dev.meta.ai/docs/models
META_MODEL_RERANK=muse-spark-1.3

GEMINI_API_KEY=
GEMINI_MODEL=                     # [VERIFY] free-tier model in AI Studio

LLM_BASE_URL=                     # openai_compat: Groq / OpenRouter / http://localhost:11434/v1
LLM_API_KEY=
LLM_MODEL=

# --- Transcription ---
WHISPER_MODEL=auto                # auto | tiny | base | small | medium | large-v3
WHISPER_DEVICE=auto               # auto | cpu | cuda
WHISPER_COMPUTE_TYPE=auto

# --- Clips ---
MIN_SEC=20
MAX_SEC=60                        # [VERIFY] Shorts max length; keep configurable
WINDOW_MIN=6
AUDIO_NORMALIZE=1

# --- Upload ---
UPLOAD_DEFAULT_PRIVACY=private
UPLOAD_MAX_PER_DAY=3
```

## 16. Suggested execution order for a part-time developer

`P0 → P1 → P2-1…P2-3 (get good clips first) → P2-4…P2-8 → P4-1 (minimal) → P3 → P4-2 → P5 → P2-10 → P6 → P7`.

Reasoning: clip quality is the biggest lever; the license gate (P3) must exist before the uploader (P5); the review UI (P4-2) is needed before anything is approved for upload.

**Prompt template for delegating a task to an AI agent:**

> Read `ROADMAP.md` sections 0, 3, and the task `<ID>`. Implement only `<ID>`. Follow the "Done when" criteria, add or update tests, run the verification commands in section 9, update README/.env.example if needed, and summarise changes plus anything marked [VERIFY] that you confirmed or could not confirm.

## 17. Open items for the owner (answers change details, not the structure)

1. Exact GPU model/VRAM → CPU: Intel(R) Core(TM) Ultra 5 225F x86_64, RAM: 32GB , GPU: NVIDIA Corporation GB206 [GeForce RTX 5060] , OS : Linux Ubuntu 26.04.
2. Does the Muse subscription include API credits -> include API credits
3. Which videos will be used => random video will be potential viral
4. Target language(s) for captions/metadata => indonesia
