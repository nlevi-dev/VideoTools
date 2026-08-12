# VideoTools

A collection of Python scripts for video processing tasks.

## Requirements

- Python 3.11
- `opencv-python`, `easyocr`, `Pillow`, `python-Levenshtein`, `tqdm`, `torch`, `torchvision`, `pyannote.audio`, `PyQt6`

```bash
pip install opencv-python easyocr Pillow python-Levenshtein tqdm torch torchvision pyannote.audio PyQt6
```

Also requires `ffmpeg` / `ffprobe` on `PATH`.

---

## Tools

### Burnt-in subtitle extractor

Extracts hardcoded (burnt-in) subtitles from a video using OCR and saves them as SRT + JSON.

**Scripts:** `subtitle_extractor.py`, `subtitle_checker.py`

#### Extraction

```bash
./subtitle_extractor.py <video> [--bbox X Y W H FROM_MS TO_MS] [--lang LANG [LANG ...]] [--step N] [--out OUTPUT.srt]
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

**Output:** `<video>.srt` and `<video>.json`. The JSON contains the same entries as the SRT plus the OCR bounding boxes and the per-subtitle crop region, and is used by the checker and remover.

**Processing pipeline:**
- OCR is run on the active crop region for each sampled frame via EasyOCR; frames outside all defined time ranges are skipped
- All OCR bounding boxes are kept for masking; only detections tall enough (global 20th-percentile height filter) contribute to the subtitle text
- Text is normalised: `;`→`,`, `:`→`.`, non-alphanumeric/punctuation stripped, spaces before punctuation removed
- Language-specific rules (currently Portuguese `pt`): `Eeu`→`E eu`, `eeu`→`e eu`, `Evocê`→`E você`, `evocê`→`e você`, standalone `0` replaced with `O` or `o` depending on sentence position
- Consecutive frames with identical text are deduplicated into a single timed segment
- Similar segments (Levenshtein distance ≤ `min(max(3, len // 4), 12)`) are collapsed, with short blank gaps of up to 5 frames bridged
- Segments shorter than 500 ms are dropped

**Examples:**

```bash
# Interactive bbox selection, Portuguese
./subtitle_extractor.py movie.mkv --lang pt

# Single known bbox covering the full video, sample every 3rd frame
./subtitle_extractor.py movie.mkv --bbox 100 820 1720 120 0 9999999 --lang pt --step 3

# Two regions for different parts of the video
./subtitle_extractor.py movie.mkv --bbox 100 820 1720 120 0 180000 --bbox 100 900 1720 120 180000 9999999 --lang pt

# Dump raw pre-collapse segments for inspection
./subtitle_extractor.py movie.mkv --bbox 100 820 1720 120 0 9999999 --lang pt --debug

# Re-run collapse+filter on a debug JSON without re-doing OCR
./subtitle_extractor.py --debug_in movie.debug.json
./subtitle_extractor.py movie.mkv --debug_in movie.debug.json  # reads fps from video
```

#### Review

```bash
./subtitle_checker.py <video> [--json FILE]
```

Opens each subtitle entry at its middle frame with the extracted text overlaid in red and the OCR detection boxes drawn. Navigate with ENTER (next), BACKSPACE (previous), Q or ENTER on the last entry to quit. Progress is shown in the terminal via tqdm.

```bash
./subtitle_checker.py movie.mkv
./subtitle_checker.py movie.mkv --json custom.json
```

---

### Subtitle refiner

Interactively review and edit the JSON produced by the extractor and diarizer. Scrub through the video, edit subtitle text and speaker labels, and snap chunk boundaries to the exact frame.

**Script:** `subtitle_refiner.py`

```bash
./subtitle_refiner.py <video> [--json FILE]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--json` | JSON file from extractor (default: `<video>.json`) |

**Layout:**
- Left: video frame with subtitle text and OCR bounding boxes overlaid, seekbar (zoomed to the visible timeline window), subtitle timeline bar, current time
- Right: boundary preview frame, subtitle text editor, speaker editor, speaker occurrence counts, key reference

**Timeline:** colored by speaker (grey if no speaker data). Scroll wheel to zoom, click to seek to the start of a chunk. The seekbar range tracks the visible timeline window.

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
| Ctrl+Z | Undo last snap (unlimited depth) |
| Ctrl+S | Save — overwrites the JSON and exports the SRT |
| Escape | Quit |

Snapping a start boundary automatically stores `pos − 1 frame` to compensate for the 1-frame visual offset applied on display.

**Examples:**

```bash
./subtitle_refiner.py movie.mkv
./subtitle_refiner.py movie.mkv --json custom.json
```

---

### Burnt-in subtitle remover

Removes hardcoded subtitles from a video using STTN (Spatial-Temporal Transformer Networks) inpainting. Reads the JSON produced by the extractor to know exactly which frames and regions to inpaint.

**Script:** `subtitle_remover.py`

**Requires:** `sttn/infer_model.pth` — copy from your STTN model source (gitignored).

```bash
./subtitle_remover.py <video> [--json FILE] [--out FILE] [--dil-x N] [--dil-y N] [--dil-t N]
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
- Per-frame masks are built from the per-subtitle OCR bounding boxes (each subtitle carries its own crop region), dilated spatially (40 px horizontal, 10 px vertical by default) and temporally (±5 frames by default)
- Frames are read sequentially; frames needing inpainting are batched in groups of 50
- Each batch is inpainted with STTN: the frame strip covering the subtitle region is scaled to 640×120, processed by the transformer, then blended back using the per-frame mask
- A sub progress bar tracks the STTN inference steps within each batch
- Inpainted frames are piped directly to ffmpeg; plain frames are written straight through
- ffmpeg re-encodes video using the original codec with audio copied

**Examples:**

```bash
./subtitle_remover.py movie.mkv
./subtitle_remover.py movie.mkv --json custom.json --out clean.mkv
./subtitle_remover.py movie.mkv --dil-x 30 --dil-t 8
```

---

### Speaker diarizer

Assigns speaker labels to subtitle segments by running pyannote speaker diarization on the video audio and overlap-matching the resulting speaker turns to the subtitle timestamps. Rewrites the JSON in-place with a `speaker` field added to each entry.

**Script:** `subtitle_diarizer.py`

**Requires:** `HF_TOKEN` environment variable set to a HuggingFace token with access to `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.

```bash
./subtitle_diarizer.py <video> [--json FILE] [--num-speakers N] [--debug]
```

| Argument | Description |
|---|---|
| `video` | Input video file (default: `work/video.mp4`) |
| `--json` | JSON file from extractor (default: `<video>.json`) |
| `--num-speakers N` | Expected number of speakers (optional hint for pyannote) |
| `--debug` | Also write a speaker-tagged SRT as `<video>.speakers.srt` |

Audio is extracted to `<video>.wav` next to the input file and reused on subsequent runs. Diarization progress is shown via tqdm.

**Examples:**

```bash
./subtitle_diarizer.py movie.mp4
./subtitle_diarizer.py movie.mp4 --num-speakers 2 --debug
./subtitle_diarizer.py movie.mp4 --json custom.json
```

---

### Video encoder

Encodes (and optionally slices) an input video into `work/video.mp4` for use by all other tools.

**Script:** `video_in_encoder.py`

```bash
./video_in_encoder.py <video> [--start HH:MM:SS] [--end HH:MM:SS]
```

| Argument | Description |
|---|---|
| `video` | Input video file |
| `--start HH:MM:SS` | Start time (default: beginning) |
| `--end HH:MM:SS` | End time (default: end of file) |

Uses CUDA hardware acceleration (`h264_nvenc`) if available, otherwise falls back to `libx264`. Output is always `work/video.mp4` relative to the script.

**Examples:**

```bash
./video_in_encoder.py movie.mkv
./video_in_encoder.py movie.mkv --start 00:05:00 --end 01:20:00
```

---

*More tools coming.*

---

## Credits

The STTN inpainting model and supporting code (`sttn/`) are adapted from
[video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover)
by YaoFANGUK, licensed under the Apache License 2.0.
