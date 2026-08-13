"""Remove burnt-in subtitles from a video using STTN inpainting."""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

from sttn.auto_sttn import InpaintGenerator
from sttn.sttn_utils import Stack, ToTorchFormatTensor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "sttn", "infer_model.pth")
DEFAULT_VIDEO = os.path.join(SCRIPT_DIR, "work", "video.mp4")

MODEL_W, MODEL_H = 640, 120
NEIGHBOR_STRIDE = 5
REF_LENGTH = 10
BATCH_SIZE = 50

_to_tensors = transforms.Compose([Stack(), ToTorchFormatTensor()])


# ── model ──────────────────────────────────────────────────────────────────────

def load_model(device):
    model = InpaintGenerator().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu")["netG"])
    model.eval()
    return model


# ── mask building ──────────────────────────────────────────────────────────────

def build_inpaint_set(subtitles, frame_count, fps, dil_t=5) -> set[int]:
    """Return the set of frame indices that need inpainting (includes temporal dilation)."""
    raw: set[int] = set()
    for sub in subtitles:
        start_f = int(sub["start_ms"] / 1000 * fps)
        end_f   = int(sub["end_ms"]   / 1000 * fps)
        for fi in range(start_f, end_f + 1):
            if fi < frame_count:
                raw.add(fi)
    expanded: set[int] = set()
    for fi in raw:
        for delta in range(-dil_t, dil_t + 1):
            ni = fi + delta
            if 0 <= ni < frame_count:
                expanded.add(ni)
    return expanded


def get_frame_mask(frame_idx, subtitles, fps, frame_h, frame_w,
                   dil_x=40, dil_y=10, dil_t=5) -> np.ndarray:
    """Build the inpainting mask for a single frame on demand."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * dil_x + 1, 2 * dil_y + 1))
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    for sub in subtitles:
        start_f = int(sub["start_ms"] / 1000 * fps)
        end_f   = int(sub["end_ms"]   / 1000 * fps)
        if not (start_f - dil_t <= frame_idx <= end_f + dil_t):
            continue
        crop = sub["crop_bbox"]
        ox, oy = crop[0], crop[1]
        sub_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        for box in sub["ocr_bboxes"]:
            pts = np.array([[int(p[0]) + ox, int(p[1]) + oy] for p in box], dtype=np.int32)
            cv2.fillPoly(sub_mask, [pts], 255)
        sub_mask = cv2.dilate(sub_mask, kernel)
        mask = cv2.bitwise_or(mask, sub_mask)
    return mask


# ── inpainting ─────────────────────────────────────────────────────────────────

def get_ref_index(neighbor_ids, length):
    return [i for i in range(0, length, REF_LENGTH) if i not in neighbor_ids]


def inpaint_batch(model, device, frames_scaled: list[np.ndarray], pbar=None) -> list[np.ndarray]:
    """Run STTN on a list of already-cropped+scaled frames; return same-size results."""
    n = len(frames_scaled)
    feats = _to_tensors(frames_scaled).unsqueeze(0) * 2 - 1
    feats = feats.to(device)
    comp_frames: list = [None] * n
    with torch.no_grad():
        feats = model.encoder(feats.view(n, 3, MODEL_H, MODEL_W))
        _, c, fh, fw = feats.size()
        feats = feats.view(1, n, c, fh, fw)
        for f in range(0, n, NEIGHBOR_STRIDE):
            neighbor_ids = list(range(max(0, f - NEIGHBOR_STRIDE),
                                      min(n, f + NEIGHBOR_STRIDE + 1)))
            ref_ids = get_ref_index(neighbor_ids, n)
            pred_feat = model.infer(feats[0, neighbor_ids + ref_ids])
            pred_img = torch.tanh(model.decoder(pred_feat[:len(neighbor_ids)]))
            pred_img = ((pred_img + 1) / 2).cpu().permute(0, 2, 3, 1).numpy() * 255
            for i, idx in enumerate(neighbor_ids):
                img = pred_img[i].astype(np.uint8)
                comp_frames[idx] = img if comp_frames[idx] is None else (
                    comp_frames[idx].astype(np.float32) * 0.5 + img.astype(np.float32) * 0.5)
            if pbar is not None:
                pbar.update(1)
    return comp_frames


# ── strip geometry ─────────────────────────────────────────────────────────────

def mask_strip_bounds(mask: np.ndarray, frame_h: int, frame_w: int):
    """Return (y0, y1) of the horizontal strip that covers all mask pixels,
    sized to W * 3/16 and clamped to frame bounds."""
    strip_h = int(frame_w * 3 / 16)
    ys = np.where(mask > 0)[0]
    if len(ys) == 0:
        return None
    cy = int((ys.min() + ys.max()) / 2)
    y0 = max(0, cy - strip_h // 2)
    y1 = min(frame_h, y0 + strip_h)
    y0 = max(0, y1 - strip_h)
    return y0, y1


# ── ffmpeg helpers ─────────────────────────────────────────────────────────────

def get_video_codec(video_path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1", video_path],
        capture_output=True, text=True)
    return result.stdout.strip() or "libx264"


def open_ffmpeg_pipe(video_path, fps, frame_w, frame_h, out_path, codec):
    codec_map = {"h264": "libx264", "hevc": "libx265", "vp9": "libvpx-vp9"}
    enc = codec_map.get(codec, "libx264")
    return subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{frame_w}x{frame_h}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-i", video_path,
        "-map", "0:v", "-map", "1:a?",
        "-c:v", enc, "-crf", "18", "-preset", "slow",
        "-c:a", "copy",
        out_path,
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Remove burnt-in subtitles using STTN")
    parser.add_argument("video", default=DEFAULT_VIDEO, nargs="?")
    parser.add_argument("--json", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dil-x", type=int, default=40)
    parser.add_argument("--dil-y", type=int, default=10)
    parser.add_argument("--dil-t", type=int, default=5)
    args = parser.parse_args()

    json_path = args.json or args.video.rsplit(".", 1)[0] + ".json"
    ext = os.path.splitext(args.video)[1]
    out_path = args.out or args.video.rsplit(".", 1)[0] + "_no_subs" + ext

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    subtitles = data["subtitles"]

    cap = cv2.VideoCapture(args.video)
    fps     = cap.get(cv2.CAP_PROP_FPS)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print("Building inpaint frame set…")
    inpaint_set = build_inpaint_set(subtitles, total, fps, args.dil_t)
    print(f"Frames to inpaint: {len(inpaint_set)} / {total}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading STTN model on {device}…")
    model = load_model(device)

    codec = get_video_codec(args.video)
    print(f"Encoding with codec {codec} → {out_path}")
    ffmpeg_proc = open_ffmpeg_pipe(args.video, fps, frame_w, frame_h, out_path, codec)

    def flush_batch(batch_fis, batch_frames):
        union_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        for fi in batch_fis:
            union_mask = cv2.bitwise_or(union_mask, get_frame_mask(
                fi, subtitles, fps, frame_h, frame_w, args.dil_x, args.dil_y, args.dil_t))
        bounds = mask_strip_bounds(union_mask, frame_h, frame_w)

        if bounds is not None:
            y0, y1 = bounds
            frames_scaled = [cv2.resize(f[y0:y1], (MODEL_W, MODEL_H)) for f in batch_frames]
            n_steps = len(range(0, len(frames_scaled), NEIGHBOR_STRIDE))
            with tqdm(total=n_steps, unit="step", desc=f"  inpainting {len(batch_fis)} frames",
                      leave=False, position=1) as sub_pbar:
                comp_frames = inpaint_batch(model, device, frames_scaled, pbar=sub_pbar)

            for i, (fi, frame) in enumerate(zip(batch_fis, batch_frames)):
                if comp_frames[i] is not None:
                    comp = cv2.resize(comp_frames[i], (frame_w, y1 - y0))
                    comp = cv2.cvtColor(comp.astype(np.uint8), cv2.COLOR_RGB2BGR)
                    m = get_frame_mask(fi, subtitles, fps, frame_h, frame_w,
                                       args.dil_x, args.dil_y, args.dil_t)[y0:y1, :, np.newaxis].astype(np.float32) / 255.0
                    frame = frame.copy()
                    frame[y0:y1] = (m * comp + (1 - m) * frame[y0:y1]).astype(np.uint8)
                ffmpeg_proc.stdin.write(frame.tobytes())
        else:
            for frame in batch_frames:
                ffmpeg_proc.stdin.write(frame.tobytes())

    # ── single pass: read → batch inpaint → pipe ───────────────────────────────
    batch_fis: list[int] = []
    batch_frames: list = []

    cap = cv2.VideoCapture(args.video)
    try:
        with tqdm(total=total, unit="frame", desc="Processing") as pbar:
            for fi in range(total):
                ret, frame = cap.read()
                if not ret:
                    break

                if fi in inpaint_set:
                    batch_fis.append(fi)
                    batch_frames.append(frame)
                    if len(batch_fis) == BATCH_SIZE:
                        flush_batch(batch_fis, batch_frames)
                        batch_fis, batch_frames = [], []
                else:
                    if batch_fis:
                        flush_batch(batch_fis, batch_frames)
                        batch_fis, batch_frames = [], []
                    ffmpeg_proc.stdin.write(frame.tobytes())

                pbar.update(1)

            if batch_fis:
                flush_batch(batch_fis, batch_frames)
    finally:
        cap.release()
        ffmpeg_proc.stdin.close()
        ffmpeg_proc.wait()

    print("Done.")


if __name__ == "__main__":
    main()
