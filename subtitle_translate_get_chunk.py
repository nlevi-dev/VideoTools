"""Get the Nth 5-minute subtitle chunk for translation."""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(SCRIPT_DIR, "work", "video.json")
WINDOW_MS = 5 * 60 * 1000
TO_LANG = "en"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: subtitle_translate_get_chunk.py <chunk_idx>")
    idx = int(sys.argv[1])

    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)
    subtitles = data["subtitles"]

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
    print(f"# Chunk {idx} ({len(chunk)} subtitles, {chunk[0]['start_ms']/1000:.0f}s – {chunk[-1]['end_ms']/1000:.0f}s)\n")
    for sub in chunk:
        sp = sub.get("speaker_name") or sub.get("speaker") or "UNKNOWN"
        print(f"[{sp}] {sub['text']}")


if __name__ == "__main__":
    main()
