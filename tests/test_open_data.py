# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Unit tests of the open data extension (sampling of sitting days, Italian speaker turns).

Run with `python -m tests.test_open_data` (no pytest needed) or with pytest.
"""

from __future__ import annotations

from datetime import date

from src.data.open_data import SPEAKER, pick_days, strip_accents


def test_one_day_per_month_before_2023_and_two_after():
    days = [date(2022, 3, d) for d in (1, 8, 15, 22, 29)] + [date(2024, 3, d) for d in (1, 8, 15, 22, 29)]
    picked = pick_days(days)
    assert picked == [date(2022, 3, 8), date(2024, 3, 8), date(2024, 3, 15)]


def test_a_month_with_one_sitting_keeps_it_and_old_days_are_dropped():
    assert pick_days([date(2015, 6, 2), date(2024, 8, 1)]) == [date(2024, 8, 1)]


def test_speaker_headers_split_the_turns_but_not_the_text():
    body = ("PRESIDENTE. Ha facolta. DAVIDE AIELLO (M5S). Grazie, Presidente. Il PNRR e la UE. "
            "LUIGI D'ERAMO, Sottosegretario di Stato per l'Agricoltura. Signor Presidente, rispondo.")
    heads = [m.group(0).strip() for m in SPEAKER.finditer(body)]
    assert heads == ["PRESIDENTE.", "DAVIDE AIELLO (M5S).",
                     "LUIGI D'ERAMO, Sottosegretario di Stato per l'Agricoltura."]


def test_accents_are_removed_like_in_the_organizers_text():
    assert strip_accents("perché è già così, l’ho detto") == "perche e gia cosi, l'ho detto"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
