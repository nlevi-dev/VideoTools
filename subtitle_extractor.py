"""Extract burnt-in subtitles from a video file and save as SRT."""
import argparse
import json
import re
from datetime import timedelta

import cv2
import easyocr
from Levenshtein import distance as lev_distance
from tqdm import tqdm

WINDOW = "VideoTools"
_drawing = False
_bbox = None  # (x, y, w, h)
_start = None

def _mouse_cb(event, x, y, flags, param):
    global _drawing, _bbox, _start
    if event == cv2.EVENT_LBUTTONDOWN:
        _drawing = True
        _start = (x, y)
        _bbox = None
    elif event == cv2.EVENT_MOUSEMOVE and _drawing:
        _bbox = (*_start, x - _start[0], y - _start[1])
    elif event == cv2.EVENT_LBUTTONUP:
        _drawing = False
        _bbox = (*_start, x - _start[0], y - _start[1])

def select_bbox(video_path: str) -> tuple[int, int, int, int]:
    """Open video with seekbar; drag to draw bbox. Press ENTER to confirm."""
    global _bbox, _drawing, _start
    _bbox = None
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, _mouse_cb)
    cv2.createTrackbar("Frame", WINDOW, 0, total - 1, lambda _: None)
    pos = -1
    frame = None
    while True:
        tb = cv2.getTrackbarPos("Frame", WINDOW)
        if tb != pos:
            pos = tb
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if not ret:
                frame = None
        if frame is None:
            cv2.waitKey(30)
            continue
        display = frame.copy()
        if _bbox:
            x, y, w, h = _bbox
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(display, "Drag bbox, ENTER to confirm, Q to quit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WINDOW, display)
        key = cv2.waitKey(30) & 0xFF
        if key == 13 and _bbox:  # ENTER
            break
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled")
    cap.release()
    cv2.destroyAllWindows()
    x, y, w, h = _bbox
    if w < 0:
        x, w = x + w, -w
    if h < 0:
        y, h = y + h, -h
    result = (x, y, w, h)
    print(f"bbox: {list(result)}")
    return result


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
    threshold = min(max(3, longer // 4), 12)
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


def write_srt(subtitles: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for i, sub in enumerate(subtitles, 1):
            f.write(f"{i}\n")
            f.write(f"{ms_to_srt_time(sub['start_ms'])} --> "
                    f"{ms_to_srt_time(sub['end_ms'])}\n")
            f.write(f"{sub['text']}\n\n")


def extract(video_path: str, bbox: tuple, langs: list[str],
            step: int, out_path: str, debug: bool = False):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    reader = easyocr.Reader(langs, gpu=True)

    subtitles: list[dict] = []  # {text, start_ms, end_ms, ocr_bboxes}
    raw_segments: list[dict] = []  # pre-collapse, pre-filter (debug)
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
                        seg = {
                            "text": current_text,
                            "start_ms": current_start_ms,
                            "end_ms": frame_ms,
                            "ocr_bboxes": current_bboxes,
                        }
                        subtitles.append(seg)
                        if debug:
                            raw_segments.append(seg)
                    current_text = text
                    current_start_ms = frame_ms
                    current_bboxes = ocr_bboxes

            pbar.update(1)
            frame_idx += 1

    # flush last segment
    if current_text:
        end_ms = int((frame_idx / fps) * 1000)
        seg = {"text": current_text, "start_ms": current_start_ms,
               "end_ms": end_ms, "ocr_bboxes": current_bboxes}
        subtitles.append(seg)
        if debug:
            raw_segments.append(seg)

    cap.release()

    if debug:
        stem = out_path.rsplit(".", 1)[0]
        with open(stem + ".debug.json", "w", encoding="utf-8") as f:
            json.dump({"crop_bbox": list(bbox), "fps": fps, "subtitles": raw_segments}, f,
                      ensure_ascii=False, indent=2)
        write_srt(raw_segments, stem + ".debug.srt")
        print(f"Debug: {len(raw_segments)} raw segments written to {stem}.debug.srt + .debug.json")

    subtitles = collapse_similar(subtitles, fps)
    subtitles = [s for s in subtitles if s["end_ms"] - s["start_ms"] >= 500]

    json_path = out_path.rsplit(".", 1)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"crop_bbox": list(bbox), "subtitles": subtitles}, f, ensure_ascii=False, indent=2)

    write_srt(subtitles, out_path)

    print(f"Saved {len(subtitles)} subtitles to {out_path} + {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract burnt-in subtitles to SRT")
    parser.add_argument("video", nargs="?", help="Input video file")
    parser.add_argument("--bbox", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Subtitle region (skip interactive selection)")
    parser.add_argument("--lang", nargs="+", default=["en"],
                        help="OCR language(s), e.g. --lang en de (default: en)")
    parser.add_argument("--step", type=int, default=1,
                        help="Process every Nth frame (default: 1 = every frame)")
    parser.add_argument("--out", default=None,
                        help="Output SRT path (default: <video>.srt)")
    parser.add_argument("--debug", action="store_true",
                        help="Also write pre-collapse raw segments as <out>.debug.srt + .debug.json")
    parser.add_argument("--debug_in", default=None, metavar="DEBUG_JSON",
                        help="Skip video processing; reprocess a .debug.json through collapse+filter")
    args = parser.parse_args()

    if args.debug_in:
        with open(args.debug_in, encoding="utf-8") as f:
            data = json.load(f)
        raw_segments = data["subtitles"]
        crop_bbox = data["crop_bbox"]
        if args.video:
            cap = cv2.VideoCapture(args.video)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
        else:
            fps = data.get("fps", 25.0)
        stem = args.debug_in.replace(".debug.json", "")
        out = args.out or stem + ".srt"
        subtitles = collapse_similar(raw_segments, fps)
        subtitles = [s for s in subtitles if s["end_ms"] - s["start_ms"] >= 500]
        json_path = out.rsplit(".", 1)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"crop_bbox": crop_bbox, "subtitles": subtitles}, f, ensure_ascii=False, indent=2)
        write_srt(subtitles, out)
        print(f"Saved {len(subtitles)} subtitles to {out} + {json_path}")
        return

    if not args.video:
        parser.error("video is required unless --debug_in is used")

    bbox = tuple(args.bbox) if args.bbox else select_bbox(args.video)
    out = args.out or args.video.rsplit(".", 1)[0] + ".srt"

    extract(args.video, bbox, args.lang, args.step, out, debug=args.debug)


if __name__ == "__main__":
    main()
