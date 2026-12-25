"""Local Ollama Vision-Language Model (VLM) curator for artist slideshow images."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import requests
from PIL import Image

from .config import Config
from .image_ops import make_vlm_preview_base64

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a photo curator for a widescreen TV music slideshow (JRiver Theater View).
Evaluate ONLY the visible image pixels to decide whether it is a good backdrop for the given musical artist.

ACCEPT (is_relevant=true, has_watermark=false, has_heavy_text=false, quality_score >= 6) for:
- Promotional / press photographs and studio portraits of the artist or band.
- Live concert and stage performance photographs.
- Tasteful widescreen fanart backdrops, including ones featuring the artist or band's name/logo.
- Photos with small, unobtrusive photographer/source attribution credits tucked into a corner or edge.

REJECT (is_relevant=false OR has_watermark=true OR has_heavy_text=true OR low quality_score) ONLY if the image:
- Has intrusive stock-agency watermarks across the photo (e.g. Getty, Alamy, Shutterstock, Dreamstime, WireImage) or camera date stamps.
- Is a cluttered concert flyer/tour-date schedule, tracklist/back-cover scan, webpage screenshot, or meme.
- Is severely blurry, heavily pixelated/compressed, badly cropped (e.g. faces/heads cut off), or clearly unrelated to music/the artist.

Do NOT confuse text from the user prompt with text inside the image itself.

Respond ONLY with valid JSON matching this exact schema:
{
  "is_relevant": true,
  "has_watermark": false,
  "has_heavy_text": false,
  "quality_score": 8,
  "reason": "Clean widescreen promotional portrait with good lighting and no intrusive watermarks."
}"""

_VIDEO_SYSTEM_PROMPT = """You are a photo curator for a widescreen TV media center backdrop slideshow (JRiver Theater View).
Evaluate ONLY the visible image pixels to decide whether it is a clean, cinematic backdrop for the given movie or TV series.

ACCEPT (is_relevant=true, has_watermark=false, has_heavy_text=false, quality_score >= 6) for:
- Clean widescreen cinematic backdrops, scene stills, key art, or official cast/production photographs.
- Tasteful textless fanart or backdrops with a clean title logo (without cluttered poster text).

REJECT (is_relevant=false OR has_watermark=true OR has_heavy_text=true OR low quality_score) ONLY if the image:
- Has intrusive stock-agency watermarks (Getty, Alamy, Shutterstock, etc.) or website watermarks.
- Is a cluttered theatrical poster with cast billing blocks, release dates, review quotes, or DVD/Blu-ray cover scans.
- Has burned-in subtitles, TV channel logos/news tickers, webpage screenshots, or severe blur/compression.

Do NOT confuse text from the user prompt with text inside the image itself.

Respond ONLY with valid JSON matching this exact schema:
{
  "is_relevant": true,
  "has_watermark": false,
  "has_heavy_text": false,
  "quality_score": 8,
  "reason": "Clean widescreen cinematic backdrop with strong framing and no intrusive text or watermarks."
}"""


_JSON_SCHEMA_MARKER = "Respond ONLY with valid JSON matching this exact schema:"


def build_system_prompt(base_prompt: str, extra_rules: str = "") -> str:
    """Append optional user-supplied curation rules while keeping the JSON schema instruction last."""
    extra = extra_rules.strip()
    if not extra:
        return base_prompt
    addition = f"Additional user curation rules (apply these alongside the rules above):\n- {extra}\n\n"
    if _JSON_SCHEMA_MARKER in base_prompt:
        head, tail = base_prompt.split(_JSON_SCHEMA_MARKER, 1)
        return f"{head}{addition}{_JSON_SCHEMA_MARKER}{tail}"
    return f"{base_prompt}\n\n{addition}"


@dataclass
class CurationVerdict:
    is_relevant: bool
    has_watermark: bool
    has_heavy_text: bool
    quality_score: int
    reason: str

    def is_accepted(self, min_score: int) -> bool:
        return (
            self.is_relevant
            and not self.has_watermark
            and not self.has_heavy_text
            and self.quality_score >= min_score
        )


def parse_verdict_json(raw_text: str) -> CurationVerdict:
    """Parse JSON verdict cleanly even if wrapped in markdown fences."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.S)
        if brace:
            text = brace.group(0)

    data = json.loads(text)
    score_raw = data.get("quality_score", 0)
    try:
        score = max(1, min(10, int(round(float(score_raw)))))
    except (TypeError, ValueError):
        score = 1

    return CurationVerdict(
        is_relevant=bool(data.get("is_relevant", False)),
        has_watermark=bool(data.get("has_watermark", False)),
        has_heavy_text=bool(data.get("has_heavy_text", False)),
        quality_score=score,
        reason=str(data.get("reason", "")).strip()[:300],
    )


class OllamaCurator:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.session = requests.Session()

    def check_health(self) -> tuple[bool, list[str]]:
        """Verify Ollama is reachable and return installed model names."""
        resp = self.session.get(
            f"{self.config.ollama_host}/api/tags",
            timeout=self.config.request_timeout_seconds,
        )
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        target = self.config.ollama_model
        found = any(m == target or m.startswith(f"{target}:") for m in models)
        return found, models

    def evaluate(
        self, img: Image.Image, artist_name: str, source: str, *, allow_square: bool = False
    ) -> CurationVerdict:
        del source  # Judge pixels only so source names never bias watermark detection
        preview_b64 = make_vlm_preview_base64(img, max_dim=1024)
        framing = (
            "TV slideshow photo (landscape or square artist portrait)"
            if allow_square
            else "widescreen TV slideshow image"
        )
        user_prompt = (
            f"Evaluate this candidate {framing} for the musical artist {artist_name}. "
            "Judge only the visual content of the image and return JSON."
        )
        return self._call_vision(
            preview_b64,
            build_system_prompt(_SYSTEM_PROMPT, self.config.ollama_music_prompt_extra),
            user_prompt,
        )

    def evaluate_video(
        self, img: Image.Image, title: str, media_kind: str, year: str | None = None
    ) -> CurationVerdict:
        preview_b64 = make_vlm_preview_base64(img, max_dim=1024)
        kind_label = "movie" if media_kind == "movie" else "TV series"
        label = f"{title} ({year})" if year else title
        user_prompt = (
            f"Evaluate this candidate widescreen TV slideshow backdrop for the {kind_label} {label}. "
            "Judge only the visual content of the image and return JSON."
        )
        return self._call_vision(
            preview_b64,
            build_system_prompt(_VIDEO_SYSTEM_PROMPT, self.config.ollama_video_prompt_extra),
            user_prompt,
        )

    def _call_vision(
        self, preview_b64: str, system_prompt: str, user_prompt: str
    ) -> CurationVerdict:
        payload = {
            "model": self.config.ollama_model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": self.config.ollama_keep_alive,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt, "images": [preview_b64]},
            ],
        }
        resp = self.session.post(
            f"{self.config.ollama_host}/api/chat",
            json=payload,
            timeout=self.config.ollama_timeout_seconds,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("Ollama returned empty response content")
        return parse_verdict_json(content)
