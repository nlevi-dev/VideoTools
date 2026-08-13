"""Generate a translation agent instruction file and configure the chunk tools."""
import argparse
import json
import os
import re
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(SCRIPT_DIR, "subtitle_translate_agent.md")

GET_CHUNK_PATH   = os.path.join(SCRIPT_DIR, "subtitle_translate_get_chunk.py")
SUBMIT_CHUNK_PATH = os.path.join(SCRIPT_DIR, "subtitle_translate_submit_chunk.py")

# ── TMDB scraping ─────────────────────────────────────────────────────────────

def _playwright_get(url: str) -> str:
    from playwright.sync_api import sync_playwright
    from playwright_stealth import Stealth
    with Stealth().use_sync(sync_playwright()) as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            viewport={"width": 1080, "height": 720},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        )
        page = ctx.new_page()
        page.goto(url, timeout=30000)
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except:
            pass
        html = page.content()
        browser.close()
    return html


def fetch_tmdb(url: str) -> tuple[str, list[str]]:
    from bs4 import BeautifulSoup
    url = url.rstrip("/")
    main_html = _playwright_get(url)
    soup = BeautifulSoup(main_html, "html.parser")
    title_tag = soup.find("title")
    title = re.sub(r"\s*[—–-].*$", "", title_tag.get_text(strip=True)) if title_tag else None
    title = re.sub(r"\s*\(\d{4}\)$", "", title).strip() if title else None

    cast_html = _playwright_get(url + "/cast")
    csoup = BeautifulSoup(cast_html, "html.parser")
    chars = [el.get_text(strip=True) for el in csoup.select("p.character") if el.get_text(strip=True)]
    return title, chars


# ── language helpers ───────────────────────────────────────────────────────────

LANG_NAMES = {
    "en": "English", "pt": "Portuguese", "hu": "Hungarian", "es": "Spanish",
    "fr": "French",  "de": "German",     "it": "Italian",   "ja": "Japanese",
    "zh": "Chinese", "ru": "Russian",    "ko": "Korean",    "nl": "Dutch",
    "pl": "Polish",  "sv": "Swedish",    "tr": "Turkish",
}


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code, code.upper())


def patch_tool(path: str, to_lang: str):
    """Rewrite the TO_LANG constant in a chunk tool script."""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    src = re.sub(r'^TO_LANG\s*=\s*"[^"]*"', f'TO_LANG = "{to_lang}"', src, flags=re.MULTILINE)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)


def write_stripped_json(from_lang: str, json_path: str):
    """Write a bbox-stripped copy of json_path as video.<from_lang>.json."""
    with open(json_path, encoding="utf-8") as f:
        src = json.load(f)
    subs = [
        {k: v for k, v in s.items() if k not in ("ocr_bboxes", "crop_bbox")}
        for s in src["subtitles"]
    ]
    out_path = json_path.rsplit(".", 1)[0] + f".{from_lang}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"subtitles": subs}, f, ensure_ascii=False, indent=2)
    print(f"Written: {out_path}")


def write_md(from_lang: str | None, to_lang: str, title: str | None = None, characters: list[str] | None = None):
    python = subprocess.check_output(["which", "python"], text=True).strip()
    from_line = f"**Source language:** {lang_name(from_lang)} (`{from_lang}`)" if from_lang else "_Source language not specified — infer from the dialogue._"
    to_line   = f"**Target language:** {lang_name(to_lang)} (`{to_lang}`)"
    title_line = f"**Title:** {title}" if title else ""
    if characters:
        char_block = "\n".join(f"- {c}" for c in characters)
        char_section = f"**Known characters** (list may be incomplete):\n{char_block}"
    else:
        char_section = ""
    context_extra = ("\n" + "\n\n".join(filter(None, [title_line, char_section]))) if any([title_line, char_section]) else ""

    md = f"""# Translation Agent

## Context

{from_line}
{to_line}{context_extra}

## Your task

Translate the subtitle text of this film chunk by chunk into {lang_name(to_lang)}.
Each subtitle line is prefixed with the speaker name for context — do **not** include the speaker tag in your translation output.

Important notes:
- The speaker identification may contain occasional mistakes — use the dialogue context to judge.
- Preserve the tone, register, and style of each speaker as best you can.
- Do not merge or split lines — the output must have **exactly** the same number of lines as the input chunk.
- If you spot a speaker identification mistake while translating, note it but continue translating.
- At the very end, after all chunks are processed, output a **Mistakes summary** section listing any speaker misattributions or other issues you noticed, with the chunk index and line content.

## Tools

All tools are Python scripts located next to this file. Run them from the project directory.

### Get a chunk

```
{python} subtitle_translate_get_chunk.py <chunk_idx>
```

Prints the subtitles for the Nth 5-minute window, one line per subtitle entry:
```
[Speaker Name] Original line of dialogue.
```

If `chunk_idx` is out of range, the script exits with an error — that means you have processed all chunks.

### Submit translations for a chunk

```
{python} subtitle_translate_submit_chunk.py <chunk_idx> <line1|line2|...>
```

The pipe-separated list **must have exactly as many entries as there are subtitle lines in that chunk**.
Translations are written to the output JSON. If the count doesn't match, the script exits with an error.

## Workflow

1. Start with chunk 0: `{python} subtitle_translate_get_chunk.py 0`
2. Translate each line into {lang_name(to_lang)}, keeping the same count.
3. Submit: `{python} subtitle_translate_submit_chunk.py 0 Translation one|Translation two|...`
4. Move to the next chunk and repeat until get_chunk reports no more chunks.
5. After the last chunk, output your **Mistakes summary**.

Work through every chunk in order. Do not skip any.
"""
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Written: {MD_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Generate translation agent instructions")
    parser.add_argument("--from", dest="from_lang", default=None, metavar="LANG",
                        help="Source language code, e.g. pt (optional)")
    parser.add_argument("--to", required=True, metavar="LANG",
                        help="Target language code, e.g. en")
    parser.add_argument("--tmdb", default=None, metavar="URL",
                        help="TMDB movie URL to scrape title and character list")
    args = parser.parse_args()

    to_lang = args.to.lower()
    from_lang = args.from_lang.lower() if args.from_lang else None

    title, characters = None, []
    if args.tmdb:
        print("Fetching TMDB metadata…")
        title, characters = fetch_tmdb(args.tmdb)
        print(f"  Title: {title}")
        print(f"  Characters ({len(characters)}): {', '.join(characters[:10])}{'…' if len(characters) > 10 else ''}")

    if from_lang:
        json_path = os.path.join(SCRIPT_DIR, "work", "video.json")
        write_stripped_json(from_lang, json_path)

    patch_tool(GET_CHUNK_PATH, to_lang)
    patch_tool(SUBMIT_CHUNK_PATH, to_lang)
    print(f"Patched chunk tools → TO_LANG = \"{to_lang}\"")

    write_md(from_lang, to_lang, title, characters)


if __name__ == "__main__":
    main()
