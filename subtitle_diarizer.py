"""Assign speaker labels to subtitle segments using pyannote diarization."""
import argparse
import json
import os
import subprocess

from tqdm import tqdm
from pyannote.audio import Pipeline

from subtitle_extractor import write_srt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_VIDEO = os.path.join(SCRIPT_DIR, "work", "video.mp4")


def extract_audio(video_path: str) -> str:
    wav_path = video_path.rsplit(".", 1)[0] + ".wav"
    if not os.path.exists(wav_path):
        print(f"Extracting audio → {wav_path}")
        subprocess.run([
            "ffmpeg", "-y", "-i", video_path,
            "-ac", "1", "-ar", "16000", "-vn", wav_path,
        ], check=True)
    else:
        print(f"Reusing existing audio: {wav_path}")
    return wav_path


def get_speaker(start_s: float, end_s: float, speaker_segments: list) -> str | None:
    best, best_overlap = None, 0.0
    for s_start, s_end, speaker in speaker_segments:
        overlap = min(end_s, s_end) - max(start_s, s_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best = speaker
    return best


def main():
    parser = argparse.ArgumentParser(description="Assign speaker labels to subtitle JSON")
    parser.add_argument("video", default=DEFAULT_VIDEO, nargs="?", help="Input video file")
    parser.add_argument("--json", default=None, help="JSON file (default: <video>.json)")
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="Expected number of speakers (optional hint for pyannote)")
    parser.add_argument("--debug", action="store_true",
                        help="Also write a speaker-tagged SRT as <video>.speakers.srt")
    args = parser.parse_args()

    json_path = args.json or args.video.rsplit(".", 1)[0] + ".json"

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN environment variable not set")

    wav_path = extract_audio(args.video)

    print("Loading pyannote diarization pipeline…")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", token=hf_token)

    print("Running diarization…")
    kwargs = {"num_speakers": args.num_speakers} if args.num_speakers else {}
    with tqdm(total=1000, unit="step", desc="Diarizing") as pbar:
        last = 0
        def _hook(*args, **kwargs):
            nonlocal last
            completed = kwargs.get("completed")
            total = kwargs.get("total")
            nonlocal last
            if completed is not None and total:
                pos = int(completed / total * 1000)
                pbar.update(pos - last)
                last = pos
        diarization = pipeline(wav_path, hook=_hook, **kwargs)
        pbar.update(1000 - last)

    annotation = (diarization.speaker_diarization
                  if hasattr(diarization, "speaker_diarization") else diarization)
    speaker_segments = [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    for sub in data["subtitles"]:
        start_s = sub["start_ms"] / 1000
        end_s = sub["end_ms"] / 1000
        sub["speaker"] = get_speaker(start_s, end_s, speaker_segments)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Updated {json_path} with speaker labels")

    if args.debug:
        srt_path = args.video.rsplit(".", 1)[0] + ".speakers.srt"
        tagged = [{**s, "text": f"[{s['speaker']}] {s['text']}"} for s in data["subtitles"]]
        write_srt(tagged, srt_path)
        print(f"Speaker-tagged SRT written to {srt_path}")


if __name__ == "__main__":
    main()
