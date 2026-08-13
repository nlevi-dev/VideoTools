# VideoTools

A collection of Python scripts for video processing tasks.

## Requirements

- Python 3.11
- `opencv-python`, `easyocr`, `Pillow`, `python-Levenshtein`, `tqdm`, `torch`, `torchvision`, `pyannote.audio`, `PyQt6`, `playwright`, `playwright-stealth`, `beautifulsoup4`

```bash
pip install opencv-python easyocr Pillow python-Levenshtein tqdm torch torchvision pyannote.audio PyQt6 playwright playwright-stealth beautifulsoup4
playwright install chromium
```

Also requires `ffmpeg` / `ffprobe` on `PATH`.

---

## Tools

### Video encoder

Encodes (and optionally slices) an input video into `work/video.mp4` for use by all other tools.

**Script:** `video_in_encoder.py`

```bash
python video_in_encoder.py <video> [--start HH:MM:SS] [--end HH:MM:SS]
```

| Argument | Description |
|---|---|
| `video` | Input video file |
| `--start HH:MM:SS` | Start time (default: beginning) |
| `--end HH:MM:SS` | End time (default: end of file) |

Uses CUDA hardware acceleration (`h264_nvenc`) if available, otherwise falls back to `libx264`. Audio is re-encoded to AAC 192k. Output is always `work/video.mp4` relative to the script.

**Examples:**

```bash
python video_in_encoder.py movie.mkv
python video_in_encoder.py movie.mkv --start 00:05:00 --end 01:20:00
```

---

### Burnt-in subtitle extractor

Extracts hardcoded (burnt-in) subtitles from a video using OCR and saves them as SRT + JSON.

**Script:** `subtitle_extractor.py`

```bash
python subtitle_extractor.py <video> [--bbox X Y W H FROM_MS TO_MS] [--lang LANG [LANG ...]] [--step N] [--out OUTPUT.srt]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--bbox X Y W H FROM_MS TO_MS` | Subtitle region with time range in ms; may be repeated for multiple regions |
| `--lang` | One or more EasyOCR language codes (default: `en`) |
| `--step N` | Process every Nth frame (default: `1` = every frame) |
| `--out` | Output SRT path (default: `<video>.srt`) |
| `--debug` | Also write pre-collapse raw segments as `<out>.debug.srt` + `.debug.json` |
| `--debug_in FILE` | Skip video processing; reprocess a `.debug.json` through collapse+filter |

If `--bbox` is omitted, an interactive window opens where you can seek through the video and define one or more subtitle regions:
- Drag to draw a box (green)
- Press **S** to set the start time at the current seek position (box turns yellow)
- Press **E** to set the end time and commit the box (box turns red and is locked to that time range)
- Repeat for additional regions — time ranges must not overlap
- A box drawn without S/E defaults to the full video range
- Press **ENTER** when done

The committed `--bbox` arguments are printed to the terminal so you can reuse them.

**Output:** `<video>.srt` and `<video>.json`. The JSON contains the same entries as the SRT plus the OCR bounding boxes and the per-subtitle crop region, and is used by the checker, refiner, and remover.

**Processing pipeline:**
- OCR is run on the active crop region for each sampled frame via EasyOCR; frames outside all defined time ranges are skipped
- All OCR bounding boxes are kept for masking; only detections tall enough (global 20th-percentile height filter) contribute to the subtitle text
- Text is normalised: `;`→`,`, `:`→`.`, non-alphanumeric/punctuation stripped, spaces before punctuation removed
- Language-specific rules (currently Portuguese `pt`): various common OCR join errors corrected, standalone `0` replaced with `O` or `o` depending on sentence position
- Consecutive frames with identical text are deduplicated into a single timed segment
- Similar segments (Levenshtein distance ≤ `min(max(3, len // 4), 12)`) are collapsed, with short blank gaps of up to 5 frames bridged
- Segments shorter than 500 ms are dropped

**Examples:**

```bash
# Interactive bbox selection, Portuguese
python subtitle_extractor.py work/video.mp4 --lang pt

# Single known bbox covering the full video, sample every 3rd frame
python subtitle_extractor.py work/video.mp4 --bbox 100 820 1720 120 0 9999999 --lang pt --step 3

# Two regions for different parts of the video
python subtitle_extractor.py work/video.mp4 --bbox 100 820 1720 120 0 180000 --bbox 100 900 1720 120 180000 9999999 --lang pt

# Dump raw pre-collapse segments for inspection
python subtitle_extractor.py work/video.mp4 --bbox 100 820 1720 120 0 9999999 --lang pt --debug

# Re-run collapse+filter on a debug JSON without re-doing OCR
python subtitle_extractor.py --debug_in movie.debug.json
python subtitle_extractor.py work/video.mp4 --debug_in movie.debug.json  # reads fps from video
```

---

### Subtitle checker

Reviews extracted subtitles by showing the middle frame of each subtitle entry with the extracted text and OCR bounding boxes overlaid.

**Script:** `subtitle_checker.py`

```bash
python subtitle_checker.py <video> [--json FILE]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--json` | JSON file from extractor (default: `<video>.json`) |

Navigate with **ENTER** (next), **BACKSPACE** (previous), **Q** or **ENTER** on the last entry to quit. Progress is shown via tqdm.

**Examples:**

```bash
python subtitle_checker.py work/video.mp4
python subtitle_checker.py work/video.mp4 --json custom.json
```

---

### Subtitle refiner

Interactively review and edit the JSON produced by the extractor and diarizer. Scrub through the video, edit subtitle text and speaker labels, and snap chunk boundaries to the exact frame.

**Script:** `subtitle_refiner.py`

```bash
python subtitle_refiner.py <video> [--json FILE]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--json` | JSON file from extractor (default: `<video>.json`) |

**Layout:**
- Left: video frame with subtitle text and OCR bounding boxes overlaid, seekbar (zoomed to the visible timeline window), subtitle timeline bar, current time and cursor position
- Right: boundary preview frame, subtitle text editor, speaker editor, speaker/speaker_name field toggle, delete button, speaker occurrence counts, key reference

**Timeline:** colored by speaker (grey if no speaker data). Scroll wheel to zoom, click to seek to the start of a chunk. The seekbar range tracks the visible timeline window.

**Speaker field toggle:** checkbox to switch between editing/displaying the `speaker` field (raw diarization labels, e.g. `SPEAKER_00`) and the `speaker_name` field (human-readable names assigned by the speaker identification agent). Affects the edit field, timeline color coding, and speaker counts.

**Boundary preview:** when inside a subtitle chunk, shows the adjacent frame one step outside the current position — `pos − 1f` in the first half of the chunk, `pos + 1f` in the second half — with its own subtitle overlay, useful for verifying boundary placement.

**Keyboard shortcuts:**

| Key | Action |
|---|---|
| N | Jump to current chunk's end, or next chunk's start |
| B | Jump to current chunk's start, or previous chunk's end |
| H / J | Seek −1 / +1 frame |
| Y / U | Seek −1 / +1 second |
| G | Snap current/last chunk's **end** to current position |
| K | Snap current/next chunk's **start** to current position |
| M | Snap the nearest chunk boundary (any start or end) to current position |
| Ctrl+Z | Undo last snap or delete (unlimited depth) |
| Ctrl+S | Save — overwrites the JSON and exports the SRT |
| Escape | Quit |

Snapping a start boundary automatically stores `pos − 1 frame` to compensate for the 1-frame visual offset applied on display.

**Examples:**

```bash
python subtitle_refiner.py work/video.mp4
python subtitle_refiner.py work/video.mp4 --json custom.json
```

---

### Burnt-in subtitle remover

Removes hardcoded subtitles from a video using STTN (Spatial-Temporal Transformer Networks) inpainting. Reads the JSON produced by the extractor to know exactly which frames and regions to inpaint.

**Script:** `subtitle_remover.py`

**Requires:** `sttn/infer_model.pth` — copy from your STTN model source (gitignored).

```bash
python subtitle_remover.py <video> [--json FILE] [--out FILE] [--dil-x N] [--dil-y N] [--dil-t N]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--json` | JSON file from extractor (default: `<video>.json`) |
| `--out` | Output path (default: `<video>_no_subs<ext>`) |
| `--dil-x N` | Horizontal mask dilation in pixels (default: `40`) |
| `--dil-y N` | Vertical mask dilation in pixels (default: `10`) |
| `--dil-t N` | Temporal mask dilation in frames (default: `5`) |

**Processing pipeline:**
- Per-frame masks are built from the per-subtitle OCR bounding boxes, dilated spatially and temporally
- Frames needing inpainting are batched in groups of 50
- Each batch is inpainted with STTN: the frame strip covering the subtitle region is scaled to 640×120, processed by the transformer, then blended back using the per-frame mask
- Inpainted frames are piped directly to ffmpeg; plain frames are written straight through
- ffmpeg re-encodes video using the original codec with audio copied

**Examples:**

```bash
python subtitle_remover.py work/video.mp4
python subtitle_remover.py work/video.mp4 --json custom.json --out clean.mkv
python subtitle_remover.py work/video.mp4 --dil-x 30 --dil-t 8
```

---

### Speaker diarizer

Assigns speaker labels to subtitle segments by running pyannote speaker diarization on the video audio and overlap-matching the resulting speaker turns to the subtitle timestamps. Writes a `speaker` field to each entry in the JSON.

**Script:** `subtitle_diarizer.py`

**Requires:** `HF_TOKEN` environment variable set to a HuggingFace token with access to `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.

```bash
python subtitle_diarizer.py <video> [--json FILE] [--num-speakers N] [--debug]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--json` | JSON file from extractor (default: `<video>.json`) |
| `--num-speakers N` | Expected number of speakers (optional hint for pyannote) |
| `--debug` | Also write a speaker-tagged SRT as `<video>.speakers.srt` |

Audio is extracted to `<video>.wav` next to the input file and reused on subsequent runs.

**Examples:**

```bash
python subtitle_diarizer.py movie.mp4
python subtitle_diarizer.py movie.mp4 --num-speakers 2 --debug
python subtitle_diarizer.py movie.mp4 --json custom.json
```

---

### Speaker identifier

Generates an agent instruction file (`subtitle_identify_speaker_agent.md`) that guides an LLM to identify human-readable speaker names from the diarization labels and write them as `speaker_name` in the JSON. Optionally scrapes title and character list from TMDB for context.

**Script:** `subtitle_identify_speaker.py`

**Agent tooling:** `subtitle_identify_speaker_get_chunk.py`, `subtitle_identify_speaker_submit_chunk.py`

```bash
python subtitle_identify_speaker.py [--tmdb URL]
```

| Argument | Description |
|---|---|
| `--tmdb URL` | TMDB movie URL to scrape title and character list (optional) |

Writes `subtitle_identify_speaker_agent.md` next to the script (gitignored). Paste the contents of that file into an LLM chat session — the agent will iteratively call the chunk tools to read the transcript and submit speaker name mappings until all chunks are processed.

**Agent tools** (called by the LLM, not directly by the user):

`subtitle_identify_speaker_get_chunk.py <chunk_idx>` — prints the Nth 5-minute window as `[SPEAKER_XX] text` lines.

`subtitle_identify_speaker_submit_chunk.py <chunk_idx> <name1|name2|...>` — writes `speaker_name` for each subtitle in the chunk. The pipe-separated list must match the chunk length exactly.

**Examples:**

```bash
python subtitle_identify_speaker.py
python subtitle_identify_speaker.py --tmdb https://www.themoviedb.org/movie/12345
```

---

### Subtitle translator

Generates an agent instruction file (`subtitle_translate_agent.md`) that guides an LLM to translate the subtitle text chunk by chunk into a target language, writing results to a language-suffixed JSON file (e.g. `video.en.json`). Optionally scrapes title and character list from TMDB for context.

If `--from` is provided, also writes a bbox-stripped copy of `work/video.json` as `work/video.<from>.json` (e.g. `work/video.pt.json`) for use by the output encoder.

**Script:** `subtitle_translate.py`

**Agent tooling:** `subtitle_translate_get_chunk.py`, `subtitle_translate_submit_chunk.py`

```bash
python subtitle_translate.py --to LANG [--from LANG] [--tmdb URL]
```

| Argument | Description |
|---|---|
| `--to LANG` | Target language code, e.g. `en`, `hu`, `pt` (required) |
| `--from LANG` | Source language code — also writes `work/video.<from>.json` stripped of OCR bbox data |
| `--tmdb URL` | TMDB movie URL to scrape title and character list (optional) |

Patches the `TO_LANG` constant in both chunk tools to the target language, then writes `subtitle_translate_agent.md` next to the script (gitignored). Paste the contents of that file into an LLM chat session — the agent will iteratively translate each chunk and submit the results until all chunks are processed. At the end the agent outputs a **Mistakes summary** of any speaker misattributions it noticed.

The output JSON (`work/video.<lang>.json`) has the same structure as the source JSON but with `ocr_bboxes` and `crop_bbox` stripped and `text` replaced by the translation.

**Agent tools** (called by the LLM, not directly by the user):

`subtitle_translate_get_chunk.py <chunk_idx>` — prints the Nth 5-minute window as `[speaker_name] text` lines.

`subtitle_translate_submit_chunk.py <chunk_idx> <line1|line2|...>` — writes translated text for each subtitle in the chunk. The pipe-separated list must match the chunk length exactly.

**Examples:**

```bash
python subtitle_translate.py --to en --from pt
python subtitle_translate.py --to hu --from pt --tmdb https://www.themoviedb.org/movie/12345
python subtitle_translate.py --to en
```

---

### Output encoder

Encodes the final output MKV(s) with muxed SRT subtitle tracks and full TMDB metadata embedded in the container. Produces 720p and 1080p outputs (720p only if the source is below 1080p).

**Script:** `video_out_encoder.py`

**Requires:** `playwright`, `playwright-stealth`, `beautifulsoup4` for TMDB scraping.

```bash
python video_out_encoder.py [out] [--tmdb URL] [--audio_primary_lang LANG] [--sub_primary_lang LANG]
```

| Argument | Description |
|---|---|
| `out` | Output base name without resolution/extension (optional) |
| `--tmdb URL` | TMDB movie URL — scrapes title, year, tagline, overview, genres, rating, director, writers, cast, status, original language, budget, revenue |
| `--audio_primary_lang LANG` | 2-char language code of the audio stream to mark as default |
| `--sub_primary_lang LANG` | 2-char language code of the subtitle track to mark as default |

If `out` is omitted, the output base name is inferred from the TMDB title and year (e.g. `Down.Quixote.2022`). Either `out` or `--tmdb` must be provided.

**Source video:** uses `work/video_no_subs.mp4` if present, otherwise `work/video.mp4`.

**Subtitle tracks:** all `work/video.??.json` files are converted to SRT and muxed in. English is the default track if present, otherwise the first alphabetically, overridable with `--sub_primary_lang`.

**Output filenames:** `work/<base>.720p.x265.mkv` and `work/<base>.1080p.x265.mkv`.

**Codec:** `hevc_nvenc` with CUDA if available, otherwise `libx265`. Audio is copied from the source.

**TMDB metadata embedded as MKV tags:** `TITLE`, `DATE_RELEASED`, `COMMENT` (tagline), `DESCRIPTION` (overview), `GENRE`, `RATING`, `DIRECTOR`, `WRITTEN_BY`, `ACTOR` (full cast list), `ORIGINAL_MEDIA_TYPE`.

**Examples:**

```bash
python video_out_encoder.py --tmdb https://www.themoviedb.org/movie/12345
python video_out_encoder.py "My.Movie" --tmdb https://www.themoviedb.org/movie/12345
python video_out_encoder.py --tmdb https://www.themoviedb.org/movie/12345 --sub_primary_lang en --audio_primary_lang pt
```

---

## Typical workflow

1. **Encode** — `video_in_encoder.py` to produce `work/video.mp4`
2. **Extract** — `subtitle_extractor.py` to produce `work/video.srt` + `work/video.json`
3. **Refine** — `subtitle_refiner.py` to fix boundaries and text
4. **Diarize** — `subtitle_diarizer.py` to add `speaker` labels to the JSON
5. **Identify speakers** — `subtitle_identify_speaker.py` + LLM agent to add `speaker_name` labels
6. **Translate** — `subtitle_translate.py --from <src> --to <tgt>` + LLM agent to produce `work/video.<tgt>.json`; the `--from` flag also writes `work/video.<src>.json` for the output encoder
7. **Remove** — `subtitle_remover.py` to inpaint the original subtitles out of the video, producing `work/video_no_subs.mp4`
8. **Output** — `video_out_encoder.py --tmdb <url>` to produce the final MKV(s) with subtitles and metadata

---

## Credits

The STTN inpainting model and supporting code (`sttn/`) are adapted from
[video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover)
by YaoFANGUK, licensed under the Apache License 2.0.
