"""Review extracted subtitles: shows the middle frame of each subtitle entry."""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import ImageDraw, ImageFont, Image
from tqdm import tqdm

WINDOW = "VideoTools"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VIDEO = os.path.join(SCRIPT_DIR, "work", "video.mp4")

_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 56)


def draw_text(frame, text: str):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)

    words = text.split()
    lines, current = [], []
    for word in words:
        test = " ".join(current + [word])
        if draw.textbbox((0, 0), test, font=_FONT)[2] > img.width - 40:
            if current:
                lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))

    line_h = draw.textbbox((0, 0), "A", font=_FONT)[3]
    total_h = line_h * len(lines)
    y = (img.height - total_h) // 2
    for line in lines:
        w = draw.textbbox((0, 0), line, font=_FONT)[2]
        draw.text(((img.width - w) // 2, y), line, font=_FONT, fill=(255, 0, 0))
        y += line_h

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_bboxes(frame, ocr_bboxes: list, ox: int, oy: int):
    for box in ocr_bboxes:
        pts = np.array([[int(p[0]) + ox, int(p[1]) + oy] for p in box], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)


def show(cap, sub, fps):
    mid_ms = (sub["start_ms"] + sub["end_ms"]) // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(mid_ms / 1000 * fps))
    ret, frame = cap.read()
    if not ret:
        return
    crop = sub.get("crop_bbox", [0, 0, 0, 0])
    draw_bboxes(frame, sub.get("ocr_bboxes", []), crop[0], crop[1])
    frame = draw_text(frame, sub["text"])
    cv2.putText(frame, "ENTER: next  BKSP: prev  Q: quit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.imshow(WINDOW, frame)


def main():
    parser = argparse.ArgumentParser(description="Review subtitle extraction results")
    parser.add_argument("video", default=DEFAULT_VIDEO, nargs="?", help="Input video file")
    parser.add_argument("--json", default=None, help="JSON file (default: <video>.json)")
    args = parser.parse_args()

    json_path = args.json or args.video.rsplit(".", 1)[0] + ".json"
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    subtitles = data["subtitles"]
    total = len(subtitles)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)

    cv2.namedWindow(WINDOW)

    idx = 0
    pbar = tqdm(total=total, unit="sub")
    show(cap, subtitles[idx], fps)

    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        elif key == 13:  # ENTER
            if idx < total - 1:
                idx += 1
                pbar.update(1)
                show(cap, subtitles[idx], fps)
            else:
                break
        elif key == 8:  # BACKSPACE
            if idx > 0:
                idx -= 1
                pbar.update(-1)
                show(cap, subtitles[idx], fps)

    pbar.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
