"""Encode final output MKV(s) with burnt-in SRT subtitles and TMDB metadata."""
import argparse
import glob
import json
import os
import re
import subprocess
import tempfile

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR   = os.path.join(SCRIPT_DIR, "work")


# ── TMDB scraping ──────────────────────────────────────────────────────────────

def _playwright_get(url: str) -> str:
    from playwright.sync_api import sync_playwright
    from playwright_stealth import Stealth
    with Stealth().use_sync(sync_playwright()) as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            viewport={"width": 1080, "height": 720},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        page = ctx.new_page()
        page.goto(url, timeout=30000)
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        html = page.content()
        browser.close()
    return html


def fetch_tmdb(url: str) -> dict:
    from bs4 import BeautifulSoup

    url = url.rstrip("/")
    main_html = _playwright_get(url)
    soup = BeautifulSoup(main_html, "html.parser")

    # title + year
    title_tag = soup.find("title")
    raw_title = title_tag.get_text(strip=True) if title_tag else ""
    title = re.sub(r"\s*[—–-].*$", "", raw_title).strip()
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()
    year_m = re.search(r"\((\d{4})\)", raw_title)
    year = year_m.group(1) if year_m else None

    tagline_el = soup.select_one("h3.tagline")
    tagline = tagline_el.get_text(strip=True) if tagline_el else None

    overview_el = soup.select_one("div.overview p, div.overview")
    overview = overview_el.get_text(strip=True) if overview_el else None

    genres_el = soup.select_one("span.genres")
    genres = ", ".join(a.get_text(strip=True) for a in genres_el.find_all("a")) if genres_el else None

    rating_el = soup.select_one(".rating_border.rating")
    rating = None
    if rating_el:
        rating_text = rating_el.get_text(strip=True).replace("%", "").strip()
        rating = f"{rating_text}%" if rating_text.isdigit() else None

    # sidebar facts
    facts: dict[str, str] = {}
    for p in soup.select("section.facts p"):
        t = p.get_text(strip=True)
        for key in ("Status", "Original Language", "Budget", "Revenue"):
            if t.startswith(key):
                facts[key] = t[len(key):].strip()

    # cast + crew from cast page
    cast_html = _playwright_get(url + "/cast")
    csoup = BeautifulSoup(cast_html, "html.parser")

    # cast
    cast = []
    cast_h3 = next((h3 for h3 in csoup.find_all("h3") if "Cast" in h3.get_text()), None)
    if cast_h3:
        cast_container = cast_h3.find_next_sibling()
        if cast_container:
            items = cast_container.get_text(separator="|", strip=True).split("|")
            for i in range(0, len(items) - 1, 2):
                actor, character = items[i].strip(), items[i + 1].strip()
                if actor and character:
                    cast.append(f"{actor} as {character}")

    # crew: director + writers from cast page crew_wrapper divs
    directors, writers = [], []
    crew_h3 = next((h3 for h3 in csoup.find_all("h3") if "Crew" in h3.get_text()), None)
    if crew_h3:
        for div in csoup.select("div.crew_wrapper"):
            h4 = div.find("h4")
            if not h4 or h4.get_text(strip=True) not in ("Directing", "Writing"):
                continue
            dept = h4.get_text(strip=True)
            for li in div.select("li"):
                name_el = li.select_one("p a")
                role_el = li.select_one("p.episode_count_crew")
                if not name_el or not role_el:
                    continue
                name = name_el.get_text(strip=True)
                role = role_el.get_text(strip=True)
                if role == "Director":
                    directors.append(name)
                elif role in ("Screenplay", "Writer", "Story", "Novel", "Book"):
                    writers.append(f"{name} ({role})")

    return {
        "title": title,
        "year": year,
        "tagline": tagline,
        "overview": overview,
        "genres": genres,
        "rating": rating,
        "directors": directors,
        "writers": writers,
        "cast": cast,
        "status": facts.get("Status"),
        "original_language": facts.get("Original Language"),
        "budget": facts.get("Budget"),
        "revenue": facts.get("Revenue"),
    }


# ── SRT helpers ────────────────────────────────────────────────────────────────

def ms_to_srt_time(ms: int) -> str:
    h = ms // 3_600_000
    m = (ms % 3_600_000) // 60_000
    s = (ms % 60_000) // 1000
    return f"{h:02}:{m:02}:{s:02},{ms % 1000:03}"


def json_to_srt(json_path: str, srt_path: str):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, sub in enumerate(data["subtitles"], 1):
            f.write(f"{i}\n")
            f.write(f"{ms_to_srt_time(sub['start_ms'])} --> {ms_to_srt_time(sub['end_ms'])}\n")
            f.write(f"{sub['text']}\n\n")


# ── video helpers ──────────────────────────────────────────────────────────────

def get_resolution(video_path: str) -> tuple[int, int]:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", video_path],
        capture_output=True, text=True, check=True)
    w, h = r.stdout.strip().split(",")
    return int(w), int(h)


def get_audio_streams(video_path: str) -> list[dict]:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index,codec_name:stream_tags=language",
         "-of", "json", video_path],
        capture_output=True, text=True, check=True)
    return json.loads(r.stdout).get("streams", [])


def safe_filename(s: str) -> str:
    return re.sub(r"[^\w\-.]", ".", re.sub(r"\s+", ".", s)).strip(".")


# ── encoding ───────────────────────────────────────────────────────────────────

def encode(src: str, out: str, scale: int, srt_files: list[tuple[str, str, bool]],
           meta: dict, audio_streams: list[dict], primary_lang: str | None, cuda: bool):
    """
    srt_files: list of (path, lang_code, is_default)
    audio_streams: list of ffprobe stream dicts
    """
    cmd = ["ffmpeg", "-y"]

    if cuda:
        cmd += ["-hwaccel", "cuda"]

    cmd += ["-i", src]

    for srt_path, _, _ in srt_files:
        cmd += ["-i", srt_path]

    cmd += ["-avoid_negative_ts", "make_zero", "-max_interleave_delta", "0"]

    # map video + all audio + all subs
    cmd += ["-map", "0:v"]
    for i in range(len(audio_streams)):
        cmd += ["-map", f"0:a:{i}"]
    for i in range(len(srt_files)):
        cmd += ["-map", f"{i + 1}:0"]

    # video codec
    if scale < 1080:
        vf = f"scale=-2:{scale}"
    else:
        vf = f"scale=-2:{scale}"

    if cuda:
        cmd += ["-vf", vf, "-c:v", "hevc_nvenc", "-preset", "p7", "-cq", "24"]
    else:
        cmd += ["-vf", vf, "-c:v", "libx265", "-preset", "slow", "-crf", "24"]

    # audio: copy all streams, set default flag
    cmd += ["-c:a", "copy"]
    for i, stream in enumerate(audio_streams):
        lang = (stream.get("tags") or {}).get("language", "")
        is_default = (primary_lang and lang == primary_lang) or (not primary_lang and i == 0)
        cmd += [f"-disposition:a:{i}", "default" if is_default else "none"]

    # subtitles
    cmd += ["-c:s", "srt"]
    for i, (_, lang, is_default) in enumerate(srt_files):
        cmd += [f"-metadata:s:s:{i}", f"language={lang}"]
        cmd += [f"-disposition:s:{i}", "default" if is_default else "none"]

    # metadata
    def meta_args(pairs: list[tuple[str, str]]) -> list[str]:
        out = []
        for key, val in pairs:
            if val:
                out += ["-metadata", f"{key}={val}"]
        return out

    cmd += meta_args([
        ("title",              meta.get("title")),
        ("DATE_RELEASED",      meta.get("year")),
        ("COMMENT",            meta.get("tagline")),
        ("DESCRIPTION",        meta.get("overview")),
        ("GENRE",              meta.get("genres")),
        ("RATING",             meta.get("rating")),
        ("DIRECTOR",           ", ".join(meta["directors"]) if meta.get("directors") else None),
        ("WRITTEN_BY",         ", ".join(meta["writers"])   if meta.get("writers")   else None),
        ("ACTOR",              "\n".join(meta["cast"])       if meta.get("cast")      else None),
        ("ORIGINAL_MEDIA_TYPE", "Movie"),
    ])

    cmd.append(out)
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Encode final output MKV with subtitles and metadata")
    parser.add_argument("out", nargs="?", default=None, help="Output base name (without resolution/ext)")
    parser.add_argument("--tmdb", default=None, metavar="URL", help="TMDB movie URL")
    parser.add_argument("--audio_primary_lang", default=None, metavar="LANG",
                        help="2-char language code of the primary audio stream")
    parser.add_argument("--sub_primary_lang", default=None, metavar="LANG",
                        help="2-char language code to use as default subtitle track")
    args = parser.parse_args()

    # resolve source video
    no_subs = os.path.join(WORK_DIR, "video_no_subs.mp4")
    plain   = os.path.join(WORK_DIR, "video.mp4")
    src = no_subs if os.path.exists(no_subs) else plain
    if not os.path.exists(src):
        raise SystemExit(f"No source video found in {WORK_DIR}")
    print(f"Source: {src}")

    # fetch metadata
    meta: dict = {}
    if args.tmdb:
        print("Fetching TMDB metadata…")
        meta = fetch_tmdb(args.tmdb)
        print(f"  Title: {meta['title']} ({meta['year']})")
        print(f"  Director(s): {', '.join(meta['directors'])}")
        print(f"  Cast: {len(meta['cast'])} entries")

    # determine output base name
    if args.out:
        base = args.out
    elif meta.get("title"):
        parts = [safe_filename(meta["title"])]
        if meta.get("year"):
            parts.append(meta["year"])
        base = ".".join(parts)
    else:
        raise SystemExit("Provide 'out' argument or --tmdb so the title can be inferred")

    # collect subtitle JSONs: work/video.??.json
    json_files = sorted(glob.glob(os.path.join(WORK_DIR, "video.??.json")))
    if not json_files:
        print("Warning: no language subtitle JSONs found (work/video.??.json)")

    # determine default subtitle lang
    langs = [os.path.basename(p).split(".")[1] for p in json_files]
    if args.sub_primary_lang and args.sub_primary_lang in langs:
        default_lang = args.sub_primary_lang
    elif "en" in langs:
        default_lang = "en"
    elif langs:
        default_lang = sorted(langs)[0]
    else:
        default_lang = None

    # audio streams
    audio_streams = get_audio_streams(src)

    # source resolution
    src_w, src_h = get_resolution(src)
    resolutions = [720] if src_h < 1080 else [720, 1080]

    cuda = torch.cuda.is_available()
    print(f"CUDA: {'yes' if cuda else 'no'}")

    with tempfile.TemporaryDirectory() as tmpdir:
        # convert JSONs to SRT temp files
        srt_files: list[tuple[str, str, bool]] = []
        for json_path in json_files:
            lang = os.path.basename(json_path).split(".")[1]
            srt_path = os.path.join(tmpdir, f"{lang}.srt")
            json_to_srt(json_path, srt_path)
            srt_files.append((srt_path, lang, lang == default_lang))

        for res in resolutions:
            out_path = os.path.join(WORK_DIR, f"{base}.{res}p.x265.mkv")
            print(f"\nEncoding {res}p → {out_path}")
            encode(src, out_path, res, srt_files, meta, audio_streams,
                   args.audio_primary_lang, cuda)
            print(f"Done: {out_path}")


if __name__ == "__main__":
    main()
