"""Encode (and optionally slice) a video into work/video.mp4 for use by other tools."""
import argparse
import os
import subprocess

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.join(SCRIPT_DIR, "work")
OUT_PATH = os.path.join(WORK_DIR, "video.mp4")


def main():
    parser = argparse.ArgumentParser(description="Encode input video to work/video.mp4")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("--start", default=None, metavar="HH:MM:SS", help="Start time")
    parser.add_argument("--end", default=None, metavar="HH:MM:SS", help="End time")
    args = parser.parse_args()

    os.makedirs(WORK_DIR, exist_ok=True)

    cuda = torch.cuda.is_available()
    print(f"CUDA: {'yes' if cuda else 'no'}")

    cmd = ["ffmpeg", "-y"]

    if cuda:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]

    if args.start:
        cmd += ["-ss", args.start]

    cmd += ["-i", args.video]

    if args.end:
        cmd += ["-to", args.end]

    if cuda:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p7", "-cq", "18"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "18"]

    cmd += ["-c:a", "aac", "-b:a", "192k", OUT_PATH]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
