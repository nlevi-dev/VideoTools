# VideoTools

A collection of Python scripts for video processing tasks.

## Requirements

- Python 3.11
- `opencv-python`, `easyocr`, `Pillow`, `python-Levenshtein`, `tqdm`

```bash
pip install opencv-python easyocr Pillow python-Levenshtein tqdm
```

---

## Common utilities (`common.py`)

Shared across tools. Currently provides:

- `select_bbox(video_path)` — opens a video in a seekable window, lets you drag a bounding box with the mouse, and returns `(x, y, w, h)` on ENTER. Also prints the result so you can copy it for use as a CLI argument.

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

If `--bbox` is omitted, an interactive window opens where you can seek through the video and drag a box over the subtitle region. The selected coordinates are printed so you can reuse them with `--bbox`.

**Output:** `<video>.srt` and `<video>.json`. The JSON contains the same entries as the SRT plus the OCR bounding boxes and the crop region, and is used by the checker.

**Processing pipeline:**
- OCR is run on the cropped subtitle region each sampled frame via EasyOCR
- Detections are filtered by a global moving height percentile to drop noise smaller than real subtitle text
- Text is normalised: `;`→`,`, `:`→`.`, non-alphanumeric/punctuation stripped, spaces before punctuation removed
- Language-specific rules (currently Portuguese `pt`): `Eeu`→`E eu`, `eeu`→`e eu`, `Evocê`→`E você`, `evocê`→`e você`, standalone `0` replaced with `O` or `o` depending on sentence position
- Consecutive frames with identical text are deduplicated into a single timed segment
- Similar segments (Levenshtein distance ≤ 3 for short text, ≤ 7 for longer) are collapsed, with short blank gaps of up to 5 frames bridged
- Segments shorter than 500 ms are dropped

**Examples:**

```bash
# Interactive bbox selection, Portuguese
./subtitle_extractor.py movie.mkv --lang pt

# Known bbox, sample every 3rd frame
./subtitle_extractor.py movie.mkv --bbox 100 820 1720 120 --lang pt --step 3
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

*More tools coming.*
