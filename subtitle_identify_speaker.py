"""Generate an agent instruction file for speaker identification."""
import argparse
import subprocess
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(SCRIPT_DIR, "subtitle_identify_speaker_agent.md")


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


# ── markdown generation ────────────────────────────────────────────────────────

def write_md(title: str | None, characters: list[str]):
    python = subprocess.check_output(["which", "python"], text=True).strip()
    title_line = f'**Title:** {title}' if title else '_No title provided._'
    if characters:
        char_block = "\n".join(f"- {c}" for c in characters)
        char_section = f"**Known characters** (list may be incomplete):\n{char_block}"
    else:
        char_section = "_No character list provided._"

    md = f"""# Speaker Identification Agent

## Context

{title_line}

{char_section}

## Your task

The subtitle JSON for this film has speaker diarization labels (`speaker` field, e.g. `SPEAKER_00`) but no human-readable names yet. Your job is to identify who each speaker is and write the `speaker_name` field for every subtitle entry by working through the transcript chunk by chunk.

Important caveats:
- The diarization is **not precise** — speaker tags may be swapped or inconsistent within a chunk.
- The character list above is **incomplete** — there may be characters not listed.
- **Not all characters need to appear** in every chunk or at all.
- Use dialogue context, speech patterns, and any film knowledge to make your best judgement.

## Tools

All tools are Python scripts located next to this file. Run them from the project directory.

### Get a chunk

```
{python} subtitle_identify_speaker_get_chunk.py <chunk_idx>
```

Prints the subtitles for the Nth 5-minute window, one line per subtitle entry:
```
[SPEAKER_00] Some line of dialogue.
[SPEAKER_01] Another line.
```

If `chunk_idx` is out of range, the script exits with an error — that means you have processed all chunks.

### Submit speaker names for a chunk

```
{python} subtitle_identify_speaker_submit_chunk.py <chunk_idx> <name1|name2|...>
```

The pipe-separated name list **must have exactly as many entries as there are subtitle lines in that chunk** (as printed by get_chunk). Names are written to the `speaker_name` field in the JSON. If the count doesn't match, the script exits with an error.

## Workflow

1. Start with chunk 0: `{python} subtitle_identify_speaker_get_chunk.py 0`
2. Read the dialogue, reason about who is speaking each line given the film context.
3. Submit your labels: `{python} subtitle_identify_speaker_submit_chunk.py 0 Name A|Name B|Name A|...`
4. Move to the next chunk and repeat.
5. When get_chunk reports no more chunks, you are done.

Work through every chunk in order. Do not skip any.
"""
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Written: {MD_PATH}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate speaker identification agent instructions")
    parser.add_argument("--tmdb", default=None, metavar="URL",
                        help="TMDB movie URL to scrape title and character list")
    args = parser.parse_args()

    title, characters = None, []
    if args.tmdb:
        print("Fetching TMDB metadata…")
        title, characters = fetch_tmdb(args.tmdb)
        print(f"  Title: {title}")
        print(f"  Characters ({len(characters)}): {', '.join(characters[:10])}{'…' if len(characters) > 10 else ''}")

    write_md(title, characters)


if __name__ == "__main__":
    main()
