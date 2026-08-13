"""Submit speaker_name labels for the Nth 5-minute subtitle chunk."""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(SCRIPT_DIR, "work", "video.json")
WINDOW_MS = 5 * 60 * 1000


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: subtitle_identify_speaker_submit_chunk.py <chunk_idx> <name1,name2,...>")
    idx = int(sys.argv[1])
    names = sys.argv[2].split(",")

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
    if len(names) != len(chunk):
        sys.exit(f"Length mismatch: chunk has {len(chunk)} subtitles but {len(names)} names provided")

    for sub, name in zip(chunk, names):
        sub["speaker_name"] = name.strip()

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Updated chunk {idx} ({len(chunk)} subtitles) in {JSON_PATH}")


if __name__ == "__main__":
    main()
