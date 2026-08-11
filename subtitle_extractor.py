#!/home/levente/miniconda3/envs/tf21/bin/python
"""Extract burnt-in subtitles from a video file and save as SRT."""
import argparse
import json
import re
from datetime import timedelta

import cv2
import easyocr
from Levenshtein import distance as lev_distance
from tqdm import tqdm

from common import select_bbox

_ALLOWED = re.compile(r"[^\w .!?,]")  # strip everything except word chars + basic punct
_MULTI_SPACE = re.compile(r" {2,}")
_SPACE_BEFORE_PUNCT = re.compile(r" +([.!?,])")
_STANDALONE_ZERO = re.compile(r"(?<![\S])0(?![\S])")


def _replace_zero(m: re.Match, text: str) -> str:
    pos = m.start()
    before = text[:pos].rstrip()
    if not before or before[-1] in ".!?":
        return "O"
    return "o"


def normalise(text: str, langs: list[str]) -> str:
    text = text.replace(";", ",").replace(":", ".")
    text = _ALLOWED.sub("", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    if "pt" in langs:
        text = re.sub(r"\bEeu\b", "E eu", text)
        text = re.sub(r"\beeu\b", "e eu", text)
        text = re.sub(r"\bEvocê\b", "E você", text)
        text = re.sub(r"\bevocê\b", "e você", text)
        text = _STANDALONE_ZERO.sub(lambda m: _replace_zero(m, text), text)
    return text


def is_similar(a: str, b: str) -> bool:
    longer = max(len(a), len(b))
    threshold = 3 if longer <= 20 else 7
    return lev_distance(a, b) <= threshold


def collapse_similar(subtitles: list[dict], fps: float, gap_frames: int = 5) -> list[dict]:
    if not subtitles:
        return []
    gap_ms = gap_frames / fps * 1000
    groups: list[list[dict]] = []
    current_group = [subtitles[0]]
    i = 1
    while i < len(subtitles):
        sub = subtitles[i]
        last = current_group[-1]
        if is_similar(sub["text"], last["text"]):
            current_group.append(sub)
        elif (sub["text"] == "" and
              i + 1 < len(subtitles) and
              sub["start_ms"] - last["end_ms"] <= gap_ms and
              is_similar(subtitles[i + 1]["text"], last["text"])):
            # bridge: skip blank gap and absorb next
            current_group.append(subtitles[i + 1])
            i += 1
        else:
            groups.append(current_group)
            current_group = [sub]
        i += 1
    groups.append(current_group)

    result = []
    for group in groups:
        best = min(group, key=lambda s: len(s["text"]))
        result.append({
            "text": best["text"],
            "start_ms": group[0]["start_ms"],
            "end_ms": group[-1]["end_ms"],
            "ocr_bboxes": best["ocr_bboxes"],
        })
    return result


def ms_to_srt_time(ms: int) -> str:
    td = timedelta(milliseconds=ms)
    total_s = int(td.total_seconds())
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02}:{m:02}:{s:02},{ms % 1000:03}"


def _bbox_height(box: list) -> int:
    ys = [p[1] for p in box]
    return max(ys) - min(ys)


def ocr_frame(reader: easyocr.Reader, frame, bbox: tuple, all_heights: list) -> tuple[str, list]:
    x, y, w, h = bbox
    crop = frame[y:y + h, x:x + w]
    results = reader.readtext(crop, detail=1, paragraph=False)
    if not results:
        return "", []
    heights = [_bbox_height(r[0]) for r in results]
    all_heights.extend(heights)
    if len(all_heights) > 1000:
        all_heights[:] = sorted(all_heights)[::2]
    threshold = 0.8 * sorted(all_heights)[max(0, len(all_heights) // 5)]  # global 20th percentile
    results = [r for r, bh in zip(results, heights) if bh >= threshold]
    text = " ".join(r[1] for r in results).strip()
    bboxes = [[[int(c) for c in p] for p in r[0]] for r in results]
    return text, bboxes


def extract(video_path: str, bbox: tuple, langs: list[str],
            step: int, out_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    reader = easyocr.Reader(langs, gpu=True)

    subtitles: list[dict] = []  # {text, start_ms, end_ms, ocr_bboxes}
    current_text = ""
    current_start_ms = 0
    current_bboxes: list = []
    all_heights: list[int] = []

    frame_idx = 0
    with tqdm(total=total, unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                raw_text, ocr_bboxes = ocr_frame(reader, frame, bbox, all_heights)
                text = normalise(raw_text, langs)
                frame_ms = int((frame_idx / fps) * 1000)

                if text != current_text:
                    if current_text:
                        subtitles.append({
                            "text": current_text,
                            "start_ms": current_start_ms,
                            "end_ms": frame_ms,
                            "ocr_bboxes": current_bboxes,
                        })
                    current_text = text
                    current_start_ms = frame_ms
                    current_bboxes = ocr_bboxes

            pbar.update(1)
            frame_idx += 1

    # flush last segment
    if current_text:
        end_ms = int((frame_idx / fps) * 1000)
        subtitles.append({"text": current_text, "start_ms": current_start_ms,
                           "end_ms": end_ms, "ocr_bboxes": current_bboxes})

    cap.release()

    subtitles = collapse_similar(subtitles, fps)
    subtitles = [s for s in subtitles if s["end_ms"] - s["start_ms"] >= 500]

    json_path = out_path.rsplit(".", 1)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"crop_bbox": list(bbox), "subtitles": subtitles}, f, ensure_ascii=False, indent=2)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, sub in enumerate(subtitles, 1):
            f.write(f"{i}\n")
            f.write(f"{ms_to_srt_time(sub['start_ms'])} --> "
                    f"{ms_to_srt_time(sub['end_ms'])}\n")
            f.write(f"{sub['text']}\n\n")

    print(f"Saved {len(subtitles)} subtitles to {out_path} + {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract burnt-in subtitles to SRT")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("--bbox", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Subtitle region (skip interactive selection)")
    parser.add_argument("--lang", nargs="+", default=["en"],
                        help="OCR language(s), e.g. --lang en de (default: en)")
    parser.add_argument("--step", type=int, default=1,
                        help="Process every Nth frame (default: 1 = every frame)")
    parser.add_argument("--out", default=None,
                        help="Output SRT path (default: <video>.srt)")
    args = parser.parse_args()

    bbox = tuple(args.bbox) if args.bbox else select_bbox(args.video)
    out = args.out or args.video.rsplit(".", 1)[0] + ".srt"

    extract(args.video, bbox, args.lang, args.step, out)


if __name__ == "__main__":
    main()
