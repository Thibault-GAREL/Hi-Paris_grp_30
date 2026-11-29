# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Extend the UK Commons and the Italian Chamber up to today with open data.

The organizers' corpus stops in 2019 for the UK Commons and in September 2022 for
the Italian Chamber, so neither can be tested after ChatGPT. This module rebuilds
both from 2016 to today, from published files only (no web page is parsed):

    - UK Commons: the debate XML files published by mySociety (TheyWorkForYou,
      Open Parliament Licence), one file per sitting day.
    - Italian Chamber: the official open data of dati.camera.it (CC BY-SA), whose
      RDF dump lists every sitting, then the stenographic PDF of each sitting.

To stay light, only a fixed sample of sitting days is downloaded: 1 per month
before 2023 and 2 per month from 2023, chosen by position in the month (never by
content). The whole series of each country comes from one source, so the pre-ChatGPT
trend and the test years go through the same cleaning.

Run with basic_env (PyMuPDF reads the PDFs), from the project root:

    python -m src.data.open_data            # download what is missing, then parse
    python -m src.data.open_data --parse    # parse the files already downloaded

Raw files go to data/1-raw/open_data/ (gitignored), the speeches to
data/2-processed/corpus_text_open.parquet. Speaker names are dropped.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "1-raw" / "open_data"
OUT_FILE = PROJECT_ROOT / "data" / "2-processed" / "corpus_text_open.parquet"
LOG_FILE = PROJECT_ROOT / "outputs" / "logs" / "open-data_fetch" / "fetch.log"

UK_SOURCE = "uk_open"
IT_SOURCE = "italia_open"
FIRST_DAY = date(2016, 1, 1)
# Sitting days kept per month: 1 before ChatGPT (trend years), 2 after (test years).
PER_MONTH_BEFORE, PER_MONTH_AFTER, SWITCH_YEAR = 1, 2, 2023
TEST_SHARE = 0.3  # same 70/30 proportion as the organizers' train and test files
SEED = 30
PAUSE_S = 0.5  # between two downloads, to stay polite with the servers
HEADERS = {"User-Agent": "research-script (parliament open data)"}

UK_LIST_URL = "https://www.theyworkforyou.com/pwdata/scrapedxml/debates/"
CAMERA_DUMP_URL = "https://dati.camera.it/ocd/dump/seduta-{leg}.rdf.zip"
CAMERA_PDF_URL = "https://documenti.camera.it/leg{leg}/resoconti/assemblea/html/sed{num:04d}/stenografico.pdf"
CAMERA_LEGISLATURES = [17, 18, 19]


def log(message: str) -> None:
    """Timestamped line, on screen and in the fetch log."""
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def pick_days(days: list[date]) -> list[date]:
    """Fixed sample of sitting days, by position inside each month (never by content).

    With n days kept out of m sittings, the positions are round(k * m / (n + 1)) for
    k = 1..n (1-based, Python rounding): a sitting near the middle of the month when
    n = 1, two mid-month sittings when n = 2.
    """
    by_month = defaultdict(list)
    for day in sorted(set(days)):
        if day >= FIRST_DAY:
            by_month[(day.year, day.month)].append(day)
    picked = []
    for (year, _), month_days in sorted(by_month.items()):
        n = PER_MONTH_BEFORE if year < SWITCH_YEAR else PER_MONTH_AFTER
        n = min(n, len(month_days))
        positions = {round((i + 1) * len(month_days) / (n + 1)) - 1 for i in range(n)}
        picked += [month_days[p] for p in sorted(positions)]
    return picked


def download(url: str, path: Path) -> bool:
    """Download one file unless it is already there. True when the file exists after."""
    if path.exists() and path.stat().st_size > 0:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, headers=HEADERS, timeout=60)
        time.sleep(PAUSE_S)
    except requests.RequestException as exc:
        log(f"  failed {url} ({exc.__class__.__name__})")
        return False
    if response.status_code != 200 or not response.content:
        log(f"  failed {url} (HTTP {response.status_code})")
        return False
    path.write_bytes(response.content)
    return True


# --- UK Commons ---------------------------------------------------------------


def uk_files() -> dict[date, str]:
    """Latest version of the debate file of each sitting day (a, b, c... are revisions)."""
    listing = requests.get(UK_LIST_URL, headers=HEADERS, timeout=60).text
    latest: dict[date, str] = {}
    for y, m, d, version in re.findall(r"debates(\d{4})-(\d{2})-(\d{2})([a-z])\.xml", listing):
        day = date(int(y), int(m), int(d))
        name = f"debates{y}-{m}-{d}{version}.xml"
        if day not in latest or name > latest[day]:
            latest[day] = name
    return latest


def fetch_uk() -> None:
    files = uk_files()
    days = pick_days(list(files))
    log(f"uk       : {len(files)} sitting days listed, {len(days)} sampled since {FIRST_DAY}")
    for i, day in enumerate(days, start=1):
        name = files[day]
        download(UK_LIST_URL + name, RAW_DIR / "uk" / name)
        if i % 20 == 0 or i == len(days):
            log(f"uk       : {i}/{len(days)} files")


def parse_uk_file(path: Path) -> list[str]:
    """Text of every speech of one sitting day (speaker names are not kept)."""
    root = ET.fromstring(path.read_bytes())
    speeches = []
    for speech in root.iter("speech"):
        paragraphs = ["".join(p.itertext()) for p in speech.iter("p")]
        text = re.sub(r"\s+", " ", " ".join(paragraphs)).strip()
        if text:
            speeches.append(text)
    return speeches


# --- Italian Chamber ------------------------------------------------------------


def camera_sittings() -> list[tuple[int, int, date]]:
    """(legislature, sitting number, date) of every Assembly sitting, from the RDF dumps."""
    sittings = []
    for leg in CAMERA_LEGISLATURES:
        path = RAW_DIR / "camera" / f"seduta-{leg}.rdf.zip"
        download(CAMERA_DUMP_URL.format(leg=leg), path)
        with zipfile.ZipFile(path) as archive:
            text = archive.read(archive.namelist()[0]).decode("utf-8", "replace")
        pattern = rf"seduta\.rdf/s{leg}_(\d+)>\s+<http://purl\.org/dc/elements/1\.1/date>\s+\"(\d{{8}})\""
        for num, day in re.findall(pattern, text):
            sittings.append((leg, int(num), datetime.strptime(day, "%Y%m%d").date()))
    return sittings


def fetch_camera() -> None:
    sittings = camera_sittings()
    # Two sittings on the same day are rare: keep the first one of the day.
    first_of_day: dict[date, tuple[int, int]] = {}
    for leg, num, day in sorted(sittings):
        first_of_day.setdefault(day, (leg, num))
    days = pick_days(list(first_of_day))
    log(f"camera   : {len(sittings)} sittings listed, {len(days)} sampled since {FIRST_DAY}")
    for i, day in enumerate(days, start=1):
        leg, num = first_of_day[day]
        path = RAW_DIR / "camera" / f"leg{leg}_sed{num:04d}_{day:%Y-%m-%d}.pdf"
        download(CAMERA_PDF_URL.format(leg=leg, num=num), path)
        if i % 20 == 0 or i == len(days):
            log(f"camera   : {i}/{len(days)} files")


# Page header of the stenographic PDF: "Atti Parlamentari", "— 7 —",
# "Camera dei Deputati", "XIX LEGISLATURA — DISCUSSIONI — SEDUTA DI ...".
PAGE_HEADER = re.compile(
    r"^(?:Atti\s+Parlamentari|[–—-]\s*[\dIVXLC]+\s*[–—-]|Camera\s+dei\s+Deputati|X[IVX]*\s+LEGISLATURA\b.*)$"
)
# Start of a speaker turn: "PRESIDENTE." or two to five upper-case words, with an
# optional group "(M5S)" or role ", Sottosegretario di Stato ...", then a full stop.
CAPS = r"[A-ZÀ-ÖØ-Ý][A-ZÀ-ÖØ-Ý'’-]+"
SPEAKER = re.compile(rf"(?:^|(?<=[.!?)»] ))(?:PRESIDENTE|{CAPS}(?: {CAPS}){{1,4}})(?: \([^)]{{1,40}}\))?(?:, [^.]{{1,160}})?\. ")


def strip_accents(text: str) -> str:
    """The organizers' Italian text has no accent ("e" for "è"): do the same."""
    text = text.replace("’", "'").replace("‘", "'")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def parse_camera_file(path: Path) -> list[str]:
    """Speaker turns of one stenographic PDF, from "La seduta comincia" to "La seduta termina"."""
    import fitz  # PyMuPDF, only in basic_env

    lines = []
    with fitz.open(path) as doc:
        for page in doc:
            page_lines = page.get_text().splitlines()
            for k, line in enumerate(page_lines):
                if k < 6 and PAGE_HEADER.match(re.sub(r"\s+", " ", line.strip())):
                    continue
                lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"(?<=[a-zà-ÿ])-\n(?=[a-zà-ÿ])", "", text)  # word cut at the end of a line
    text = re.sub(r"\s+", " ", text)
    start = text.find("La seduta comincia")
    end = text.rfind("La seduta termina")
    if start < 0:
        return []
    body = text[start : end if end > start else None]
    cuts = [m for m in SPEAKER.finditer(body)]
    turns = []
    for k, match in enumerate(cuts):
        stop = cuts[k + 1].start() if k + 1 < len(cuts) else len(body)
        turn = body[match.end() : stop].strip()
        if turn:
            turns.append(strip_accents(turn))
    return turns


# --- Corpus ---------------------------------------------------------------------


def parse_all() -> Path:
    """Parse every downloaded file into one parquet of speeches (no speaker name)."""
    rows = []
    for path in sorted((RAW_DIR / "uk").glob("debates*.xml")):
        day = datetime.strptime(path.name[7:17], "%Y-%m-%d")
        try:
            speeches = parse_uk_file(path)
        except ET.ParseError as exc:
            log(f"  unreadable {path.name} ({exc})")
            continue
        rows += [(UK_SOURCE, day, text) for text in speeches]
    log(f"uk       : {sum(r[0] == UK_SOURCE for r in rows):,} speeches parsed")
    pdfs = sorted((RAW_DIR / "camera").glob("leg*_sed*.pdf"))
    for i, path in enumerate(pdfs, start=1):
        day = datetime.strptime(path.stem[-10:], "%Y-%m-%d")
        try:
            turns = parse_camera_file(path)
        except Exception as exc:  # noqa: BLE001  (a broken PDF must not stop the build)
            log(f"  unreadable {path.name} ({exc.__class__.__name__})")
            continue
        rows += [(IT_SOURCE, day, text) for text in turns]
        if i % 40 == 0 or i == len(pdfs):
            log(f"camera   : {i}/{len(pdfs)} PDFs parsed")
    log(f"camera   : {sum(r[0] == IT_SOURCE for r in rows):,} speeches parsed")

    corpus = pd.DataFrame(rows, columns=["source", "date", "clean_text"])
    corpus.insert(0, "id", "od_" + corpus.index.astype(str))
    rng = np.random.default_rng(SEED)
    corpus["split"] = np.where(rng.random(len(corpus)) < TEST_SHARE, "test", "train")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(OUT_FILE, index=False)
    summary = corpus.groupby(["source", corpus["date"].dt.year]).size().unstack(0)
    log("speeches per year:\n" + summary.to_string())
    log(f"saved    : {len(corpus):,} speeches in {OUT_FILE}")
    return OUT_FILE


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="UK Commons and Italian Chamber open data, 2016 to today.")
    parser.add_argument("--parse", action="store_true", help="only parse the files already downloaded")
    args = parser.parse_args(argv)
    if not args.parse:
        fetch_uk()
        fetch_camera()
        sizes = sum(p.stat().st_size for p in RAW_DIR.rglob("*") if p.is_file())
        log(f"download : {sizes / 1e6:.0f} MB in {RAW_DIR}")
    parse_all()


if __name__ == "__main__":
    sys.exit(main())
