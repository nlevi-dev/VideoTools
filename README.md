# VideoTools

A collection of Python scripts for video processing tasks.

## Requirements

- Python 3.11
- `opencv-python`, `easyocr`, `Pillow`, `python-Levenshtein`, `tqdm`, `torch`, `torchvision`, `pyannote.audio`

```bash
pip install opencv-python easyocr Pillow python-Levenshtein tqdm torch torchvision pyannote.audio
```

Also requires `ffmpeg` / `ffprobe` on `PATH`.

---

## Tools

### Burnt-in subtitle extractor

Extracts hardcoded (burnt-in) subtitles from a video using OCR and saves them as SRT + JSON.

**Scripts:** `subtitle_extractor.py`, `subtitle_checker.py`

#### Extraction

```bash
./subtitle_extractor.py <video> [--bbox X Y W H] [--lang LANG [LANG ...]] [--step N] [--out OUTPUT.srt]
```

| Argument | Description |
|---|---|
| `video` | Input video file |
| `--bbox X Y W H` | Skip interactive region selection and use these coordinates |
| `--lang` | One or more EasyOCR language codes (default: `en`) |
| `--step N` | Process every Nth frame (default: `1` = every frame) |
| `--out` | Output SRT path (default: `<video>.srt`) |
| `--debug` | Also write pre-collapse raw segments as `<out>.debug.srt` + `.debug.json` |
| `--debug_in FILE` | Skip video processing; reprocess a `.debug.json` through collapse+filter |

If `--bbox` is omitted, an interactive window opens where you can seek through the video and drag a box over the subtitle region. The selected coordinates are printed so you can reuse them with `--bbox`.

**Output:** `<video>.srt` and `<video>.json`. The JSON contains the same entries as the SRT plus the OCR bounding boxes and the crop region, and is used by the checker and remover.

**Processing pipeline:**
- OCR is run on the cropped subtitle region each sampled frame via EasyOCR
- Detections are filtered by a global moving height percentile to drop noise smaller than real subtitle text
- Text is normalised: `;`→`,`, `:`→`.`, non-alphanumeric/punctuation stripped, spaces before punctuation removed
- Language-specific rules (currently Portuguese `pt`): `Eeu`→`E eu`, `eeu`→`e eu`, `Evocê`→`E você`, `evocê`→`e você`, standalone `0` replaced with `O` or `o` depending on sentence position
- Consecutive frames with identical text are deduplicated into a single timed segment
- Similar segments (Levenshtein distance ≤ `min(max(3, len // 4), 12)`) are collapsed, with short blank gaps of up to 5 frames bridged
- Segments shorter than 500 ms are dropped

**Examples:**

```bash
# Interactive bbox selection, Portuguese
./subtitle_extractor.py movie.mkv --lang pt

# Known bbox, sample every 3rd frame
./subtitle_extractor.py movie.mkv --bbox 100 820 1720 120 --lang pt --step 3

# Dump raw pre-collapse segments for inspection
./subtitle_extractor.py movie.mkv --bbox 100 820 1720 120 --lang pt --debug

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

### Burnt-in subtitle remover

Removes hardcoded subtitles from a video using STTN (Spatial-Temporal Transformer Networks) inpainting. Reads the JSON produced by the extractor to know exactly which frames and regions to inpaint.

**Script:** `subtitle_remover.py`

**Requires:** `sttn/infer_model.pth` — copy from your STTN model source (gitignored).

```bash
./subtitle_remover.py <video> [--json FILE] [--out FILE] [--dil-x N] [--dil-y N] [--dil-t N]
```

| Argument | Description |
|---|---|
| `video` | Input video file |
| `--json` | JSON file from extractor (default: `<video>.json`) |
| `--out` | Output path (default: `<video>_no_subs<ext>`) |
| `--dil-x N` | Horizontal mask dilation in pixels (default: `20`) |
| `--dil-y N` | Vertical mask dilation in pixels (default: `10`) |
| `--dil-t N` | Temporal mask dilation in frames (default: `5`) |

**Processing pipeline:**
- Per-frame masks are built from the OCR bounding boxes, dilated spatially (20 px horizontal, 10 px vertical by default) and temporally (±5 frames by default)
- Frames are read sequentially; frames needing inpainting are batched in groups of 50
- Each batch is inpainted with STTN: the frame strip covering the subtitle region is scaled to 640×120, processed by the transformer, then blended back using the per-frame mask
- A sub progress bar tracks the STTN inference steps within each batch
- Inpainted frames are written to `tmp_frames/` immediately as each batch completes; plain frames are written straight through
- After all frames are written, ffmpeg reassembles the video using the original codec with audio copied, then `tmp_frames/` is deleted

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
| `video` | Input video file |
| `--json` | JSON file from extractor (default: `<video>.json`) |
| `--num-speakers N` | Expected number of speakers (optional hint for pyannote) |
| `--debug` | Also write a speaker-tagged SRT as `<video>.speakers.srt` |

Audio is extracted to `<video>.wav` next to the input file and reused on subsequent runs.

**Examples:**

```bash
./subtitle_diarizer.py movie.mp4
./subtitle_diarizer.py movie.mp4 --num-speakers 2 --debug
./subtitle_diarizer.py movie.mp4 --json custom.json
```

---

*More tools coming.*

---

## Credits

The STTN inpainting model and supporting code (`sttn/`) are adapted from
[video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover)
by YaoFANGUK, licensed under the Apache License 2.0.
