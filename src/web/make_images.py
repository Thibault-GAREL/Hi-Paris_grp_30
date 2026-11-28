# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
"""Turn the raw pictures of web/assets/image/ into the stickers shown by the page.

Usage, from the project root, with the venv basic_env (the only one with OpenCV):

    python src/web/make_images.py            # every picture
    python src/web/make_images.py capitol    # one or more pictures, by name

Each picture is cut out with GrabCut (classic graph cut, no pretrained model),
recoloured with a filter that matches the navy look of the site (duotone for the
buildings, muted colours for flags and people), then framed by a white outline
and a soft shadow, like a paper sticker. Results go to web/assets/img/ as WebP
with transparency. The raw pictures stay untouched and are not published.

The script is standalone (no import from src/), so it runs without pydantic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "web" / "assets" / "image"
OUT = ROOT / "web" / "assets" / "img"
BANNERS = ROOT / "assets"

# Palette of the site (style.css).
NAVY = (11, 19, 43)
DUO_DARK = (16, 30, 66)
DUO_MID = (84, 118, 170)
DUO_LIGHT = (232, 238, 246)

# Boxes are fractions of the picture: (left, top, right, bottom).
# rect: GrabCut box, everything outside is background.
# fg / bg: extra boxes forced to foreground / background.
# sky: boxes of background samples. Pixels close to one of their colours (Lab
#      distance < sky_tol) start as background, sure or probable (sky_sure).
# blue_bg: saturated blue pixels start as probable background (stonks chart).
# poly: outline drawn around the subject, (x, y) points. Replaces rect when the
#       background is busy (people behind): everything outside is background.
# edge_smooth: blur radius used to round off a jagged cut (pixels).
JOBS: dict[str, dict] = {
    "capitol": dict(src="Congrès américain.jpg", rect=(0.0, 0.08, 1.0, 1.0),
                    fg=[(0.2, 0.35, 0.55, 0.95), (0.36, 0.15, 0.41, 0.3), (0.0, 0.9, 0.88, 1.0)],
                    bg=[(0.68, 0.0, 1.0, 0.72), (0.0, 0.0, 0.12, 0.7), (0.0, 0.0, 0.34, 0.12),
                        (0.42, 0.0, 0.7, 0.25), (0.8, 0.72, 1.0, 0.86), (0.0, 0.0, 0.19, 0.5),
                        (0.0, 0.0, 0.28, 0.3), (0.6, 0.0, 1.0, 0.42), (0.55, 0.0, 1.0, 0.3)],
                    sky=[(0.8, 0.05, 0.95, 0.3), (0.02, 0.05, 0.1, 0.4), (0.65, 0.4, 0.75, 0.6)], sky_tol=14,
                    style="duotone", width=900),
    "assemblee": dict(src="Assemblée nationale.jpg", rect=(0.11, 0.0, 0.92, 1.0),
                      fg=[(0.2, 0.3, 0.85, 0.95)], bg=[(0.0, 0.0, 0.5, 0.12), (0.65, 0.0, 1.0, 0.12)],
                      style="duotone", width=900),
    "senat": dict(src="senat français.webp", rect=(0.05, 0.1, 0.97, 1.0),
                  fg=[(0.35, 0.45, 0.65, 0.9), (0.1, 0.7, 0.9, 0.9)], bg=[(0.0, 0.0, 1.0, 0.08)],
                  style="duotone", width=640, upscale=True),
    "commons": dict(src="House of Commons - UK.jpg", rect=(0.0, 0.0, 1.0, 1.0),
                    fg=[(0.1, 0.7, 0.97, 1.0), (0.24, 0.1, 0.27, 0.6), (0.6, 0.12, 0.65, 0.6), (0.05, 0.42, 0.1, 0.65)],
                    bg=[(0.35, 0.0, 0.55, 0.25), (0.72, 0.0, 1.0, 0.4), (0.0, 0.0, 0.18, 0.2)],
                    sky=[(0.35, 0.02, 0.55, 0.3), (0.7, 0.02, 0.98, 0.45), (0.0, 0.02, 0.04, 0.25),
                         (0.1, 0.05, 0.2, 0.25), (0.88, 0.5, 0.97, 0.57), (0.45, 0.35, 0.55, 0.42)],
                    sky_tol=16, style="duotone", width=900),
    "eu_parliament": dict(src="Parlement Europeen.jpg", rect=(0.0, 0.05, 1.0, 0.97),
                          fg=[(0.35, 0.35, 0.85, 0.8), (0.05, 0.75, 0.95, 0.97)],
                          bg=[(0.0, 0.0, 0.12, 0.45), (0.9, 0.0, 1.0, 0.5), (0.3, 0.0, 0.6, 0.1)],
                          sky=[(0.0, 0.0, 0.12, 0.5), (0.9, 0.0, 1.0, 0.5), (0.3, 0.0, 0.6, 0.1), (0.93, 0.5, 1.0, 0.72)],
                          sky_tol=18, style="duotone", width=900),
    "flag_fr": dict(src="Drapeau_de_la_France.avif", rect=(0.0, 0.0, 1.0, 1.0),
                    fg=[(0.15, 0.15, 0.3, 0.55), (0.4, 0.25, 0.55, 0.6), (0.62, 0.35, 0.82, 0.65), (0.085, 0.05, 0.11, 0.95)],
                    bg=[(0.9, 0.0, 1.0, 1.0), (0.14, 0.85, 1.0, 1.0), (0.4, 0.0, 1.0, 0.16), (0.0, 0.0, 0.07, 1.0)],
                    sky=[(0.92, 0.0, 1.0, 0.6), (0.2, 0.86, 0.9, 1.0), (0.5, 0.0, 0.9, 0.12)], sky_tol=22,
                    style="muted", width=600),
    "flag_us": dict(src="drapeau américain.jpg", rect=(0.1, 0.05, 1.0, 1.0),
                    fg=[(0.3, 0.25, 0.45, 0.45), (0.5, 0.25, 0.8, 0.55)],
                    style="muted", width=600),
    "flag_it": dict(src="drapeau italien.jpg", rect=(0.25, 0.0, 1.0, 1.0),
                    fg=[(0.36, 0.35, 0.48, 0.62), (0.55, 0.42, 0.68, 0.68), (0.75, 0.48, 0.88, 0.7),
                        (0.295, 0.25, 0.315, 0.95)], fg_core=1.0,
                    bg=[(0.95, 0.0, 1.0, 1.0), (0.35, 0.0, 1.0, 0.25), (0.35, 0.85, 1.0, 1.0), (0.0, 0.0, 0.27, 1.0)],
                    sky=[(0.0, 0.0, 0.25, 0.3), (0.0, 0.7, 0.25, 1.0), (0.93, 0.0, 1.0, 0.25)], sky_tol=30, sky_sure=True,
                    style="muted", width=600),
    "flag_uk": dict(src="drapeau royaume unis.jpg", rect=(0.0, 0.0, 1.0, 1.0),
                    fg=[(0.33, 0.2, 0.8, 0.8), (0.27, 0.1, 0.3, 0.95)],
                    bg=[(0.0, 0.0, 0.24, 1.0), (0.86, 0.0, 1.0, 1.0), (0.32, 0.0, 1.0, 0.08), (0.33, 0.97, 1.0, 1.0),
                        (0.0, 0.0, 0.255, 0.08), (0.8, 0.9, 1.0, 1.0)],
                    sky=[(0.0, 0.0, 0.24, 0.9), (0.86, 0.0, 1.0, 1.0)], sky_tol=22,
                    style="muted", width=600),
    "flag_eu": dict(src="drapeau-europeen.jpg", rect=(0.0, 0.0, 1.0, 1.0),
                    fg=[(0.2, 0.2, 0.7, 0.8), (0.125, 0.05, 0.145, 0.95)],
                    bg=[(0.55, 0.0, 1.0, 0.22), (0.86, 0.0, 1.0, 1.0), (0.0, 0.0, 0.118, 1.0), (0.17, 0.95, 1.0, 1.0),
                        (0.65, 0.0, 0.86, 0.3), (0.75, 0.0, 0.86, 0.4)],
                    sky=[(0.9, 0.0, 1.0, 0.9), (0.6, 0.0, 0.9, 0.15)], sky_tol=24,
                    style="muted", width=600),
    "trump": dict(src="Trum.webp", rect=(0.03, 0.04, 0.9, 1.0),
                  bg=[(0.88, 0.0, 1.0, 1.0), (0.0, 0.0, 0.3, 0.18), (0.43, 0.0, 0.49, 0.42), (0.8, 0.0, 0.9, 0.6)],
                  fg=[(0.6, 0.4, 0.78, 0.65), (0.5, 0.18, 0.7, 0.35), (0.3, 0.25, 0.42, 0.38),
                      (0.15, 0.72, 0.6, 1.0), (0.55, 0.72, 0.75, 1.0)],
                  sky=[(0.0, 0.0, 0.15, 0.3), (0.85, 0.0, 1.0, 0.5), (0.3, 0.0, 0.6, 0.12), (0.0, 0.55, 0.06, 0.8)],
                  sky_tol=30, sky_sure=True, style="muted", width=700),
    # Blurred people sit right behind him in dark suits, so a drawn outline does the
    # rough work. The bottom is cut straight above the blurred table.
    "xi": dict(src="Xi Jingping.jpg",
               poly=[(0.48, 0.06), (0.56, 0.07), (0.63, 0.12), (0.65, 0.25), (0.64, 0.4), (0.7, 0.44),
                     (0.77, 0.47), (0.82, 0.52), (0.85, 0.6), (0.87, 0.68), (0.9, 0.76), (0.94, 0.84),
                     (0.96, 0.91), (0.06, 0.91), (0.08, 0.8), (0.11, 0.7), (0.14, 0.6), (0.16, 0.53),
                     (0.19, 0.48), (0.26, 0.45), (0.34, 0.41), (0.33, 0.25), (0.35, 0.12), (0.42, 0.07)],
               fg=[(0.4, 0.18, 0.58, 0.4), (0.3, 0.55, 0.8, 0.88), (0.2, 0.58, 0.3, 0.8), (0.36, 0.42, 0.62, 0.55)],
               fg_core=1.0, keep_parts=1, edge_smooth=3.0, style="muted", width=600),
    "stonks": dict(src="image stonks.webp", rect=(0.0, 0.04, 0.53, 1.0),
                   fg=[(0.15, 0.08, 0.3, 0.33), (0.05, 0.45, 0.4, 0.95), (0.22, 0.44, 0.27, 0.58)],
                   bg=[(0.0, 0.0, 0.12, 0.37), (0.34, 0.0, 0.53, 0.42), (0.5, 0.42, 0.55, 1.0), (0.0, 0.85, 0.02, 1.0),
                       (0.12, 0.0, 0.15, 0.12)],
                   blue_bg=True, style="color", width=520),
    "chatgpt": dict(src="ChatGPT-Logo.svg.webp", method="alpha", style="color", width=400),
    "claude": dict(src="claude-logo.png", method="alpha", style="color", width=400),
    "qwen": dict(src="Qwen_logo.svg.webp", method="alpha", style="color", width=400),
    "deepseek": dict(src="Deepseek-logo-icon.svg.webp", method="blue", style="color", width=400),
}


# --- Masks ----------------------------------------------------------------------


def box(shape: tuple[int, int], frac: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    h, w = shape
    x0, y0, x1, y1 = frac
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def grabcut_mask(bgr: np.ndarray, job: dict) -> np.ndarray:
    """Foreground probability mask (0 or 255) from GrabCut, guided by boxes."""
    h, w = bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    if job.get("poly"):
        outline = np.array([[round(x * (w - 1)), round(y * (h - 1))] for x, y in job["poly"]], np.int32)
        cv2.fillPoly(mask, [outline], cv2.GC_PR_FGD)
    else:
        x0, y0, x1, y1 = box((h, w), job["rect"])
        mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
    if job.get("sky"):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        refs = []
        for frac in job["sky"]:
            a, b, c, d = box((h, w), frac)
            for gy in np.array_split(np.arange(b, d), 3):
                for gx in np.array_split(np.arange(a, c), 3):
                    refs.append(lab[gy[0]:gy[-1] + 1, gx[0]:gx[-1] + 1].reshape(-1, 3).mean(axis=0))
        dist = np.min([np.linalg.norm(lab - ref, axis=2) for ref in refs], axis=0)
        near = (dist < job.get("sky_tol", 20)) & (mask == cv2.GC_PR_FGD)
        mask[near] = cv2.GC_BGD if job.get("sky_sure") else cv2.GC_PR_BGD
    if job.get("blue_bg"):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        blue = (hsv[..., 0] > 100) & (hsv[..., 0] < 130) & (mask == cv2.GC_PR_FGD)
        mask[blue & (hsv[..., 1] > 110)] = cv2.GC_PR_BGD
        mask[blue & (hsv[..., 1] > 150)] = cv2.GC_BGD
    for frac in job.get("bg", []):
        a, b, c, d = box((h, w), frac)
        mask[b:d, a:c] = cv2.GC_BGD
    for frac in job.get("fg", []):
        # Only the core of a hint box is sure: the boxes are drawn by eye and
        # their corners may still hold some background.
        x0, y0, x1, y1 = frac
        core = job.get("fg_core", 0.5)
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * core / 2, (y1 - y0) * core / 2
        a, b, c, d = box((h, w), (cx - rx, cy - ry, cx + rx, cy + ry))
        mask[b:d, a:c] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, None, bgd, fgd, job.get("iterations", 8), cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def blue_mask(rgba: np.ndarray) -> np.ndarray:
    """Saturated blue pixels (the DeepSeek whale), white and transparent removed."""
    rgb = rgba[..., :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = (hsv[..., 0] > 100) & (hsv[..., 0] < 135) & (hsv[..., 1] > 90) & (rgba[..., 3] > 128)
    return np.where(blue, 255, 0).astype(np.uint8)


def clean(mask: np.ndarray, keep_parts: int = 3) -> np.ndarray:
    """Keep the large parts, fill the holes, smooth the edge."""
    k = max(3, int(round(min(mask.shape) * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        biggest = areas.max()
        order = np.argsort(areas)[::-1][:keep_parts]
        keep = [i + 1 for i in order if areas[i] >= 0.04 * biggest]
        mask = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    # Holes: background pixels not connected to the border become foreground.
    inv = cv2.bitwise_not(mask)
    padded = cv2.copyMakeBorder(inv, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 0)
    holes = flood[1:-1, 1:-1]
    small_holes = holes.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(holes, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 0.01 * mask.size:
            small_holes[labels == i] = 0  # a real gap (between pole and flag), keep it open
    return cv2.bitwise_or(mask, small_holes)


# --- Colour filters -----------------------------------------------------------------


def duotone(rgb: np.ndarray) -> np.ndarray:
    """Map the brightness to a navy, steel blue and off-white gradient."""
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    lum = np.clip((lum - 0.08) / 0.84, 0, 1) ** 0.9
    stops = np.array([DUO_DARK, DUO_MID, DUO_LIGHT], np.float32)
    low = lum[..., None] < 0.5
    t = np.where(low, lum[..., None] * 2, (lum[..., None] - 0.5) * 2)
    out = np.where(low, stops[0] + (stops[1] - stops[0]) * t, stops[1] + (stops[2] - stops[1]) * t)
    return out.astype(np.uint8)


def muted(rgb: np.ndarray) -> np.ndarray:
    """Slightly less saturated, cooler, more contrast: fits the navy page."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= 0.82
    out = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    out = (out - 128) * 1.06 + 128
    out = out * np.array([0.97, 0.99, 1.03], np.float32)
    return out.clip(0, 255).astype(np.uint8)


FILTERS = {"duotone": duotone, "muted": muted, "color": lambda rgb: rgb}


# --- Sticker ------------------------------------------------------------------------


def sticker(rgb: np.ndarray, alpha: np.ndarray, width: int, upscale: bool = False) -> Image.Image:
    """Crop to the cut-out, resize, then add a white outline and a soft shadow."""
    ys, xs = np.nonzero(alpha > 10)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgba = np.dstack([rgb, alpha])[y0:y1, x0:x1]
    img = Image.fromarray(rgba, "RGBA")
    if img.width > width or upscale:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)

    border = max(4, round(0.011 * max(img.size)))
    blur = border * 2
    pad = border + blur * 2
    canvas_size = (img.width + 2 * pad, img.height + 2 * pad)
    a = Image.new("L", canvas_size, 0)
    a.paste(img.getchannel("A"), (pad, pad))
    a_np = np.array(a)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * border + 1, 2 * border + 1))
    outline = cv2.dilate(np.where(a_np > 100, 255, 0).astype(np.uint8), kernel)
    outline = cv2.GaussianBlur(outline, (0, 0), 0.8)

    shadow_alpha = Image.fromarray(outline).filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * 0.55))
    canvas = Image.new("RGBA", canvas_size, NAVY + (0,))
    shadow = Image.new("RGBA", canvas_size, (3, 7, 20, 0))
    shadow.putalpha(shadow_alpha)
    canvas.alpha_composite(shadow, (0, round(border * 0.8)))
    white = Image.new("RGBA", canvas_size, (255, 255, 255, 0))
    white.putalpha(Image.fromarray(outline))
    canvas.alpha_composite(white)
    layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    layer.paste(img, (pad, pad))
    canvas.alpha_composite(layer)
    bbox = canvas.getchannel("A").getbbox()
    return canvas.crop(bbox)


def make(name: str, job: dict) -> Path:
    src = Image.open(RAW / job["src"])
    method = job.get("method", "grabcut")
    if method == "alpha":
        rgba = np.array(src.convert("RGBA"))
        rgb, alpha = rgba[..., :3], rgba[..., 3]
    elif method == "blue":
        rgba = np.array(src.convert("RGBA"))
        rgb, alpha = rgba[..., :3], clean(blue_mask(rgba), keep_parts=2)
    else:
        rgb = np.array(src.convert("RGB"))
        mask = clean(grabcut_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), job), job.get("keep_parts", 3))
        if job.get("edge_smooth"):
            # Blur then threshold again: the jagged edge of the cut becomes a smooth curve.
            blurred = cv2.GaussianBlur(mask, (0, 0), job["edge_smooth"])
            mask = np.where(blurred > 127, 255, 0).astype(np.uint8)
        alpha = cv2.GaussianBlur(mask, (0, 0), 0.7)
    rgb = FILTERS[job["style"]](rgb)
    out = OUT / f"{name}.webp"
    sticker(rgb, alpha, job["width"], job.get("upscale", False)).save(out, "WEBP", quality=88, method=6)
    return out


# --- Pictures kept whole ------------------------------------------------------------


def hero_photo() -> Path:
    """Black and white chamber for the opening screen, darker at the bottom."""
    img = Image.open(RAW / "Assemblée nationale.jpg").convert("L")
    arr = np.array(img).astype(np.float32)
    arr = np.clip((arr - 128) * 1.15 + 120, 0, 255)
    h = arr.shape[0]
    fade = np.linspace(1.0, 0.55, h)[:, None]
    arr = arr * fade
    rgb = np.dstack([arr * 0.96 + 2, arr * 0.98 + 4, arr + 10]).clip(0, 255).astype(np.uint8)
    out = OUT / "hero_chamber.webp"
    Image.fromarray(rgb).save(out, "WEBP", quality=82, method=6)
    return out


def key_logo(rgb: np.ndarray, low: float, high: float) -> np.ndarray:
    """Alpha of a logo printed on a flat background: distance to the background colour."""
    bg = np.median(np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3)]), axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg, axis=2)
    alpha = np.clip((dist - low) / (high - low), 0, 1)
    fg = (rgb.astype(np.float32) - (1 - alpha[..., None]) * bg) / np.maximum(alpha[..., None], 1e-3)
    return np.dstack([fg.clip(0, 255), alpha * 255]).astype(np.uint8)


def logos() -> list[Path]:
    """Hi! PARIS logo from the Hi!ckathon banner, partner logos from the theme slide."""
    paths = []
    banner = np.array(Image.open(BANNERS / "hickathon_banner.jpg").convert("RGB"))
    hi_paris = key_logo(banner[40:246, 75:385], 60, 120)
    # The banner has faint white curves behind the logo: drop what is barely opaque.
    alpha = hi_paris[..., 3].astype(np.float32) / 255
    hi_paris[..., 3] = (np.clip((alpha - 0.4) / 0.6, 0, 1) * 255).astype(np.uint8)
    out = OUT / "logo_hi_paris.webp"
    Image.fromarray(hi_paris, "RGBA").crop(Image.fromarray(hi_paris[..., 3]).getbbox()).save(out, "WEBP", quality=92, method=6)
    paths.append(out)

    theme = np.array(Image.open(BANNERS / "ai_democracy_theme.jpg").convert("RGB"))
    strip = theme[692:752, 615:1365].astype(np.float32)
    hsv = cv2.cvtColor(strip.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    white = np.clip((hsv[..., 2] - 150) / 80, 0, 1) * np.clip((90 - hsv[..., 1]) / 60, 0, 1)
    partners = np.dstack([np.full(strip.shape[:2] + (3,), 255, np.float32), white * 255]).astype(np.uint8)
    out = OUT / "logos_partners.webp"
    Image.fromarray(partners, "RGBA").crop(Image.fromarray(partners[..., 3]).getbbox()).save(out, "WEBP", quality=92, method=6)
    paths.append(out)
    return paths


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = argv or list(JOBS)
    for name in names:
        if name in JOBS:
            print(f"sticker  : {make(name, JOBS[name]).relative_to(ROOT)}")
    if not argv:
        print(f"photo    : {hero_photo().relative_to(ROOT)}")
        for path in logos():
            print(f"logo     : {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
