"""Submit translated lines for the Nth 5-minute subtitle chunk."""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(SCRIPT_DIR, "work", "video.json")
WINDOW_MS = 5 * 60 * 1000
TO_LANG = "en"


def _out_path() -> str:
    stem = JSON_PATH.rsplit(".", 1)[0]
    return f"{stem}.{TO_LANG}.json"


def _load_output() -> dict:
    out = _out_path()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            return json.load(f)
    with open(JSON_PATH, encoding="utf-8") as f:
        src = json.load(f)
    # strip spatial fields, keep only timing + speaker + empty text
    subs = [
        {k: v for k, v in s.items() if k not in ("ocr_bboxes", "crop_bbox")}
        for s in src["subtitles"]
    ]
    return {"subtitles": subs}


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: subtitle_translate_submit_chunk.py <chunk_idx> <line1,line2,...>")
    idx = int(sys.argv[1])
    lines = sys.argv[2].split("|")

    with open(JSON_PATH, encoding="utf-8") as f:
        src = json.load(f)
    subtitles = src["subtitles"]

    windows = []
    t = 0
    duration = subtitles[-1]["end_ms"] if subtitles else 0
    while t < duration:
        w = [s for s in subtitles if t <= s["start_ms"] < t + WINDOW_MS]
        if w:
            windows.append(w)
        t += WINDOW_MS

    if idx >= len(windows):
        sys.exit(f"No chunk {idx}: only {len(windows)} chunks available (0–{len(windows)-1})")

    chunk = windows[idx]
    if len(lines) != len(chunk):
        sys.exit(f"Length mismatch: chunk has {len(chunk)} subtitles but {len(lines)} lines provided")

    out_data = _load_output()
    out_subs = out_data["subtitles"]

    # match output entries by start_ms
    start_index = {s["start_ms"]: i for i, s in enumerate(out_subs)}
    for src_sub, translation in zip(chunk, lines):
        i = start_index.get(src_sub["start_ms"])
        if i is not None:
            out_subs[i]["text"] = translation.strip()

    out = _out_path()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)
    print(f"Updated chunk {idx} ({len(chunk)} subtitles) in {out}")


if __name__ == "__main__":
    main()
