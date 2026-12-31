"""LLM client and the prompts used for task-conditioned state equivalence.

The model is configured with ``PROCEDO_LLM="provider:model[:temperature]"``:

- ``openai:gpt-4o``           needs ``OPENAI_API_KEY`` (optional ``OPENAI_BASE_URL``)
- ``azure:<deployment>``      needs ``AZURE_OPENAI_API_KEY`` and ``AZURE_OPENAI_ENDPOINT``
- ``ollama:<model>``          uses ``OLLAMA_URL`` (default ``http://localhost:11434/v1``)

If ``PROCEDO_LLM`` is unset and ``OPENAI_API_KEY`` is present, ``openai:gpt-4o`` is used.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from procedo.llm_cache import cached_chat_completion

load_dotenv()

DEFAULT_MODEL_SPEC = "openai:gpt-4o"

_CLIENTS: Dict[str, Any] = {}
_CRITERIA_CACHE: Dict[str, str] = {}


def _max_retries() -> int:
    return max(1, int(os.getenv("OPENAI_MAX_RETRIES", "2")))


def get_client(provider: str) -> Any:
    """Return a cached OpenAI-compatible client for ``openai``, ``azure``, or ``ollama``."""
    provider = provider.strip().lower()
    if provider in _CLIENTS:
        return _CLIENTS[provider]

    from openai import AzureOpenAI, OpenAI

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        kwargs: Dict[str, Any] = {"api_key": api_key, "max_retries": _max_retries()}
        if os.getenv("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
        client = OpenAI(**kwargs)
    elif provider == "azure":
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if not api_key or not endpoint:
            raise ValueError("AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set")
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            max_retries=_max_retries(),
        )
    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
        client = OpenAI(base_url=base_url, api_key="ollama", max_retries=_max_retries())
    else:
        raise ValueError(f"Unsupported LLM provider {provider!r}; expected openai, azure, or ollama")

    _CLIENTS[provider] = client
    return client


def parse_model_spec(spec: Optional[str] = None) -> Tuple[str, str, float]:
    """Parse ``provider:model[:temperature]`` (defaults to ``PROCEDO_LLM``)."""
    value = spec or os.getenv("PROCEDO_LLM")
    if not value:
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Set PROCEDO_LLM (e.g. 'openai:gpt-4o') or OPENAI_API_KEY")
        value = DEFAULT_MODEL_SPEC

    parts = value.split(":")
    if len(parts) < 2:
        raise ValueError(f"Invalid model spec {value!r}; expected 'provider:model[:temperature]'")
    provider = parts[0].strip()
    model_parts = parts[1:]
    temperature = 0.0
    if len(parts) > 2:
        try:
            temperature = float(parts[-1])
            model_parts = parts[1:-1]
        except ValueError:
            pass
    return provider, ":".join(model_parts).strip(), temperature


def run_multimodal_single(user_message: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single-turn chat completion (cached in SQLite)."""
    try:
        provider, model, temperature = parse_model_spec()
        client = get_client(provider)
    except Exception as exc:
        return {"success": False, "error": f"Client init failed: {exc}"}

    messages = [user_message]

    def _invoke() -> Dict[str, Any]:
        try:
            resp = client.chat.completions.create(model=model, temperature=temperature, messages=messages)
            content = resp.choices[0].message.content if resp.choices else None
            return {"success": True, "response": content}
        except Exception as exc:
            return {"success": False, "error": f"Invocation failed: {exc}"}

    return cached_chat_completion(_invoke, model=model, temperature=temperature, messages=messages)


def _text_message(prompt: str) -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": prompt}]}


def get_task_specific_equivalence_criteria(task_description: str) -> str:
    """Derive task-specific state-equivalence rules from the task instruction."""
    task = (task_description or "").strip()
    if not task:
        return ""
    if task in _CRITERIA_CACHE:
        return _CRITERIA_CACHE[task]

    prompt = f"""You are helping define state equivalence for a UI trace merge.

TASK (what the user is trying to accomplish):
{task}

For comparing two UI screenshots during merge, we need task-specific rules for when to consider two screens "the same" vs "different".

Output a SHORT bullet list (3-6 bullets, plain text, no JSON):
1. What MUST be the same for two screens to count as "same state" for this task (e.g. "Search results panel must show the same result set", "Same file must be open").
2. What differences to IGNORE for this task (e.g. "Ignore exact timestamp in the header", "Ignore order of items in the sidebar if the set is the same").
3. Any task-specific "different state" signals (e.g. "A new dialog asking for confirmation = different state").

Important guidance:
- Do NOT assume two independent runs share identical underlying data (same document contents, same counts, same IDs, same timestamps) unless the task explicitly requires that. Avoid over-constraining to instance identity.
- Prefer criteria that focus on task-success evidence (feature enabled, setting applied, required UI element present in the correct place/state), and treat unrelated content differences as ignorable when they do not affect the task.

Keep total length under 300 words. Be concrete and specific to the task."""
    res = run_multimodal_single(_text_message(prompt))
    out = str(res["response"]).strip() if res.get("success") and res.get("response") else ""
    _CRITERIA_CACHE[task] = out
    return out


def refine_task_equivalence_criteria(
    task_description: str,
    current_criteria: str,
    mismatches: List[Dict[str, Any]],
) -> str:
    """Revise the criteria once, using terminal pairs that were judged non-equivalent."""
    if not mismatches:
        return (current_criteria or "").strip()
    numbered = "\n".join(
        f"{i}. Runs {row.get('trace_a', '?')} vs {row.get('trace_b', '?')}: {row.get('feedback', '')}"
        for i, row in enumerate(mismatches, start=1)
    )
    prompt = f"""You are revising TASK-SPECIFIC state equivalence criteria for UI screenshot comparison.

TASK (what the user is trying to accomplish):
{task_description.strip()}

CURRENT CRITERIA (may be incomplete or too strict/loose):
{current_criteria.strip() or "(none)"}

PAIRWISE TERMINAL MISMATCHES (successful traces whose final screenshots were judged NON-EQUIVALENT under the current criteria; use these to adjust what to treat as same vs different):
{numbered}

Output a REPLACEMENT short bullet list (3-8 bullets, plain text, no JSON):
1. What MUST match for two screens to count as the same state for this task.
2. What differences to IGNORE for this task when they do not affect task success.
3. When two screens must still count as DIFFERENT states.

Important guidance:
- Do NOT assume two independent runs share identical underlying data unless the task explicitly requires it. Avoid turning instance-identity differences into non-equivalence.
- Emphasize task-success evidence; do not overfit to particular example content.

Keep under 350 words. Be concrete; resolve tensions suggested by the mismatches without inventing new task goals."""
    res = run_multimodal_single(_text_message(prompt))
    return str(res["response"]).strip() if res.get("success") and res.get("response") else ""


def prepare_semantic_diff_prompt(metrics: Dict[str, Any], task_criteria: Optional[str] = None) -> str:
    """Build the prompt for judging a side-by-side (LEFT=A, RIGHT=B) screenshot pair."""
    lines = [
        "You are given a single composite image containing TWO UI screenshots placed side-by-side: LEFT = Screenshot A, RIGHT = Screenshot B (no guaranteed temporal order). They may be the same UI state captured twice or two different states.",
        "Goal: Determine STATE EQUIVALENCE, i.e. whether A and B represent the SAME underlying functional UI state (equivalent) or DIFFERENT functional UI states (non-equivalent).",
        "Mapping to result: if they are functionally the SAME state (equivalent) => result=false; if they are DIFFERENT states (non-equivalent) => result=true. This aligns with downstream merge logic that treats result=false as safe to merge.",
        "CRITICAL: Ignore OS/desktop level cosmetic differences: wallpaper, window chrome, theme (light/dark), translucency, shadows, clock/time, system tray, battery/network indicators, desktop notifications unrelated to the app, window movement/position, minor anti-aliasing, cursor blink, caret blink, subtle color shifts with no functional meaning.",
        "Focus ONLY on application/task-relevant semantics: new/removed dialogs, modals, panels, menus, toolbars, navigation items, buttons, form fields, list/table/grid content changes, enabled/disabled state, selection meaning change, validation/status messages, progress indicators, data population (e.g., search results appearing), structural layout region repurposing.",
        "Do NOT assume two independent runs share identical underlying data/content unless the task explicitly requires it. When the task is about enabling/configuring a feature, treat screens as equivalent if they show the same task-relevant feature state, even if unrelated content differs.",
    ]
    if task_criteria and task_criteria.strip():
        lines += [
            "",
            "TASK-SPECIFIC CRITERIA (use these rules when judging equivalence for this task):",
            task_criteria.strip(),
        ]
    lines += [
        "If ONLY ignored cosmetic changes are present, classify as equivalent => result=false.",
        "",
        "Metrics (for context only - do not rely blindly):",
        f"  phash_distance={metrics.get('phash_distance')}  ssim={metrics.get('ssim')}  pixel_change_ratio={metrics.get('pixel_change_ratio')}",
        "",
        "Interpretation examples:",
        "  Non-equivalent (result=true): a dialog appears/disappears; a new pane or modal; a list/table gains or loses meaningful rows; a button becomes enabled/disabled; status indicator color meaningfully changes (success/error/state); new validation or error text; navigation/tab selection changes content; previously empty data region now populated (or vice versa).",
        "  Equivalent (result=false): only wallpaper/theme/window chrome changes; window moved/resized with identical internal widgets; caret/cursor blink; subtle font rendering/anti-aliasing shift; highlight/focus ring position change without altering available actions or data; clock/time differences; minor spacing/padding tweaks; purely decorative color shade shift not altering meaning.",
        "",
        "OUTPUT REQUIREMENTS:",
        "Return EXACTLY one JSON object with two keys in this order: 'reasoning', 'result'.",
        " - reasoning: SHORT justification focusing on 1-2 concrete UI element changes OR stating 'cosmetic only'.",
        " - result: boolean true or false (unquoted).",
        "NO extra keys, no markdown, no surrounding text.",
        "If unsure or ambiguous, default to result=false (treat as equivalent).",
    ]
    return "\n".join(lines)
