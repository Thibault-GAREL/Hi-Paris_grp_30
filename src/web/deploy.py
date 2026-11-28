# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Publish web/ on the team's GitHub Pages site, https://hickathon7-group30.github.io/

Usage, from the project root:

    python -m src.web.deploy                                  # copy, commit, push
    python -m src.web.deploy --message "Add the team section" # custom commit message
    python -m src.web.deploy --dry-run                        # only show the changes

It keeps a clone of the site repository in build/site/ (never versioned), mirrors
web/ into it (raw pictures and .docx briefs excepted), then commits and pushes that
repository only. The project repository
itself is left untouched. The site is online about one minute after the push.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from src.config import PROJECT_ROOT

SITE_REPO = "https://github.com/hickathon7-group30/hickathon7-group30.github.io.git"
SITE_URL = "https://hickathon7-group30.github.io/"
WEB_DIR = PROJECT_ROOT / "web"
CLONE = PROJECT_ROOT / "build" / "site"
# Working files that stay out of the public site: the raw pictures (the page
# shows the edited copies of assets/img/, see make_images.py) and the brief.
EXCLUDED_DIRS = ("assets/image/",)
EXCLUDED_SUFFIXES = (".docx",)


def published(name: str) -> bool:
    """True for a file of web/ that belongs on the site."""
    return not name.startswith(EXCLUDED_DIRS) and not name.lower().endswith(EXCLUDED_SUFFIXES)


def git(*args: str, cwd: Path = CLONE) -> str:
    """Run one git command in the site clone and return its output."""
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def has_commits() -> bool:
    return subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=CLONE, capture_output=True).returncode == 0


def sync() -> None:
    """Make the clone an exact copy of web/ (new, changed and removed files)."""
    web_files = {p.relative_to(WEB_DIR).as_posix() for p in WEB_DIR.rglob("*") if p.is_file()}
    web_files = {name for name in web_files if published(name)}
    tracked = set(git("ls-files").splitlines()) if has_commits() else set()
    for name in sorted(tracked - web_files):
        git("rm", "-q", "--", name)
    for name in sorted(web_files):
        target = CLONE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WEB_DIR / name, target)
    git("add", "-A")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Publish web/ on GitHub Pages.")
    parser.add_argument("--message", default="Update the study website")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not CLONE.exists():
        CLONE.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "-q", SITE_REPO, str(CLONE), cwd=CLONE.parent)
        print(f"clone    : {SITE_REPO} -> build/site")
    elif has_commits():
        git("pull", "-q", "--ff-only")

    sync()
    changes = git("status", "--short")
    if not changes:
        print("nothing to publish, the site is already up to date")
        return
    print(f"changes  :\n{changes}")
    if args.dry_run:
        git("reset", "-q")
        print("dry run  : nothing committed")
        return
    git("commit", "-q", "-m", args.message)
    git("push", "-q", "origin", "HEAD:main")
    print(f"pushed   : {git('log', '--oneline', '-1')}")
    print(f"online in about a minute: {SITE_URL}")


if __name__ == "__main__":
    main()
