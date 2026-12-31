"""State equivalence: a conservative visual check, then a task-conditioned VLM judgment."""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import imagehash
import numpy as np
from PIL import Image, ImageChops, ImageDraw
from skimage.metrics import structural_similarity

from procedo.pta import State

logger = logging.getLogger(__name__)

# Two screenshots are merged without an LLM call only if all three thresholds hold.
VISUAL_PHASH_MAX = 6
VISUAL_SSIM_MIN = 0.90
VISUAL_PIXEL_MAX = 0.05


def side_by_side_png(img_a: Image.Image, img_b: Image.Image) -> bytes:
    """Render A (left) and B (right) at a common height, separated by a red line."""
    height = max(img_a.height, img_b.height)

    def _fit(im: Image.Image) -> Image.Image:
        if im.height == height:
            return im
        return im.resize((max(1, int(im.width * height / im.height)), height))

    a, b = _fit(img_a), _fit(img_b)
    canvas = Image.new("RGB", (a.width + b.width, height), (0, 0, 0))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width, 0))
    ImageDraw.Draw(canvas).line([(a.width - 1, 0), (a.width - 1, height)], fill=(255, 0, 0), width=2)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def compute_visual_metrics(path_a: str, path_b: str, *, max_thumb: int = 800) -> Dict[str, Any]:
    """Return pHash distance, SSIM, and the fraction of changed pixels between two screenshots."""
    thumb_a = Image.open(path_a).convert("RGB")
    thumb_a.thumbnail((max_thumb, max_thumb))
    thumb_b = Image.open(path_b).convert("RGB")
    thumb_b.thumbnail((max_thumb, max_thumb))

    phash_distance = int(imagehash.phash(thumb_a) - imagehash.phash(thumb_b))

    if thumb_a.size != thumb_b.size:
        w = min(thumb_a.width, thumb_b.width)
        h = min(thumb_a.height, thumb_b.height)
        thumb_a, thumb_b = thumb_a.crop((0, 0, w, h)), thumb_b.crop((0, 0, w, h))

    diff = ImageChops.difference(thumb_a, thumb_b)
    if diff.getbbox() is None:
        pixel_change_ratio = 0.0
    else:
        changed = np.array(diff).any(axis=2)
        pixel_change_ratio = float(changed.mean())

    try:
        ssim = float(structural_similarity(np.array(thumb_a), np.array(thumb_b), channel_axis=2))
    except Exception:  # e.g. images smaller than the SSIM window
        ssim = 0.0

    return {"phash_distance": phash_distance, "ssim": ssim, "pixel_change_ratio": pixel_change_ratio}


def visually_identical(metrics: Dict[str, Any]) -> bool:
    return (
        metrics["phash_distance"] <= VISUAL_PHASH_MAX
        and metrics["ssim"] >= VISUAL_SSIM_MIN
        and metrics["pixel_change_ratio"] <= VISUAL_PIXEL_MAX
    )


class StateEquivalenceChecker:
    """Decide whether two screenshots show the same functional UI state.

    Pairs that pass the visual thresholds are equivalent. Otherwise, if ``use_llm`` is set,
    a multimodal LLM judges a side-by-side composite using task-specific criteria.
    """

    def __init__(
        self,
        task_context: Optional[str] = None,
        criteria_override: Optional[str] = None,
        *,
        use_llm: bool = True,
        diff_output_dir: Optional[str | Path] = None,
    ) -> None:
        self.task_context = (task_context or "").strip() or None
        self.criteria_override = (criteria_override or "").strip() or None
        self.use_llm = use_llm
        self.diff_output_dir = Path(diff_output_dir) if diff_output_dir else None
        self._task_criteria: Optional[str] = None
        # Explanation of the most recent non-equivalent verdict (used to refine criteria).
        self.last_reasoning: Optional[str] = None

    def task_criteria(self) -> Optional[str]:
        if self.criteria_override is not None:
            return self.criteria_override
        if not self.task_context or not self.use_llm:
            return None
        if self._task_criteria is None:
            from procedo.llm import get_task_specific_equivalence_criteria

            self._task_criteria = get_task_specific_equivalence_criteria(self.task_context)
        return self._task_criteria or None

    def are_states_equivalent(self, state1: State, state2: State, position: Optional[int] = None) -> bool:
        """Return True if both states show the same functional UI state.

        ``position=0`` marks an alignment of the two initial states, which are equivalent by definition.
        """
        if position == 0:
            return True

        img_a = state1.screenshot_paths[0] if state1.screenshot_paths else None
        img_b = state2.screenshot_paths[0] if state2.screenshot_paths else None
        if not img_a or not img_b:
            self.last_reasoning = "missing_screenshot"
            return False
        if img_a == img_b:
            return True
        if not os.path.exists(img_a) or not os.path.exists(img_b):
            self.last_reasoning = "missing_screenshot"
            return False

        try:
            metrics = compute_visual_metrics(img_a, img_b)
        except Exception as exc:
            logger.warning("Visual comparison failed for %s vs %s: %s", img_a, img_b, exc)
            self.last_reasoning = f"visual_error: {exc}"
            return False

        if visually_identical(metrics):
            return True
        if not self.use_llm:
            self.last_reasoning = "below_visual_threshold"
            return False
        return self._judge_with_llm(img_a, img_b, metrics)

    def _judge_with_llm(self, img_a: str, img_b: str, metrics: Dict[str, Any]) -> bool:
        from procedo.llm import prepare_semantic_diff_prompt, run_multimodal_single

        composite = side_by_side_png(Image.open(img_a).convert("RGB"), Image.open(img_b).convert("RGB"))
        if self.diff_output_dir is not None:
            self.diff_output_dir.mkdir(parents=True, exist_ok=True)
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{Path(img_a).stem}__vs__{Path(img_b).stem}")
            (self.diff_output_dir / f"{stem}.png").write_bytes(composite)

        prompt = prepare_semantic_diff_prompt(metrics, task_criteria=self.task_criteria())
        b64 = base64.b64encode(composite).decode("utf-8")
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }
        result = run_multimodal_single(message)
        if not result.get("success"):
            self.last_reasoning = f"llm_error: {result.get('error')}"
            return False

        # The prompt asks for {"reasoning": ..., "result": bool}, where result=false means equivalent.
        match = re.search(r"\{.*\}", str(result.get("response") or ""), re.DOTALL)
        try:
            parsed = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            parsed = {}
        self.last_reasoning = parsed.get("reasoning") or "unparseable_llm_response"
        return parsed.get("result") is False
