"""
Prompt language management for RAGAnything.

Enables switching prompt templates between languages at runtime.
Addresses GitHub issue #85 — prompt language support.

Usage (process-global switch)::

    from raganything.prompt_manager import set_prompt_language, get_prompt_language

    # 将当前进程中的全部提示词切换为中文。
    set_prompt_language("zh")

    # 切回英文（默认语言）。
    set_prompt_language("en")
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict

from raganything.prompt import PROMPTS

logger = logging.getLogger(__name__)

# 保存原始英文提示词，作为规范兜底版本。
_ENGLISH_PROMPTS: Dict[str, Any] = PROMPTS.snapshot()

# 可用提示词语言注册表。
_PROMPT_LANGUAGES: Dict[str, Dict[str, Any]] = {
    "en": _ENGLISH_PROMPTS,
}

# 当前启用的语言。
_current_language: str = "en"

# 用锁保证并发场景下 PROMPTS 更新是原子的。
_PROMPTS_LOCK = threading.RLock()


def _normalize_language_code(language_code: str) -> str:
    """Normalize a language code to canonical form."""
    if not isinstance(language_code, str):
        raise TypeError(
            f"language code must be a non-empty string, got {type(language_code).__name__}"
        )
    normalized = language_code.strip().lower()
    if not normalized:
        raise ValueError("language code must be a non-empty string")
    return normalized


def _lazy_load_language(lang: str) -> Dict[str, Any]:
    """Lazily load prompt templates for a language."""
    if lang == "zh":
        from raganything.prompts_zh import PROMPTS_ZH

        return PROMPTS_ZH
    return {}


def register_prompt_language(language_code: str, prompts: Dict[str, Any]) -> None:
    """Register a new set of prompt templates for a language.

    Args:
        language_code: ISO 639-1 language code (e.g., "zh", "ja", "ko").
        prompts: Dictionary of prompt templates, using the same keys as
                 :data:`raganything.prompt.PROMPTS`.

    Example::

        from raganything.prompt_manager import register_prompt_language

        my_prompts = {"IMAGE_ANALYSIS_SYSTEM": "...in Japanese..."}
        register_prompt_language("ja", my_prompts)
    """
    lang = _normalize_language_code(language_code)
    _PROMPT_LANGUAGES[lang] = dict(prompts)
    logger.info("Registered prompt language '%s' with %d templates", lang, len(prompts))


def set_prompt_language(language: str) -> None:
    """Switch the active prompt language.

    This replaces the global ``PROMPTS`` dictionary entries with the
    corresponding language templates.  Any keys missing in the target
    language fall back to English.

    Args:
        language: Language code (e.g., "en", "zh").

    Raises:
        ValueError: If the language is not registered and cannot be
                    loaded automatically.
    """
    global _current_language

    lang = _normalize_language_code(language)

    # 尚未注册时尝试懒加载。
    if lang not in _PROMPT_LANGUAGES:
        loaded = _lazy_load_language(lang)
        if loaded:
            _PROMPT_LANGUAGES[lang] = loaded
        else:
            available = ", ".join(sorted(_PROMPT_LANGUAGES.keys()))
            raise ValueError(
                f"Unknown prompt language '{language}'. "
                f"Available: {available}. "
                f"Register new languages with register_prompt_language()."
            )

    target_prompts = _PROMPT_LANGUAGES[lang]

    # 先计算完整提示词集合，再在锁内原子替换当前快照，
    # 避免读线程观察到被清空或只更新了一半的字典。
    resolved: Dict[str, Any] = {}
    for key in _ENGLISH_PROMPTS:
        if key in target_prompts:
            resolved[key] = target_prompts[key]
        else:
            resolved[key] = _ENGLISH_PROMPTS[key]

    with _PROMPTS_LOCK:
        PROMPTS.swap(resolved)
        _current_language = lang

    logger.info("Prompt language set to '%s'", lang)


def get_prompt_language() -> str:
    """Return the currently active prompt language code."""
    return _current_language


def reset_prompts() -> None:
    """Reset all prompts back to the default English templates."""
    global _current_language
    with _PROMPTS_LOCK:
        PROMPTS.swap(_ENGLISH_PROMPTS)
        _current_language = "en"
    logger.info("Prompts reset to English defaults")


def get_available_languages() -> list[str]:
    """Return a list of all registered language codes.

    Note: Languages that can be lazily loaded (like 'zh') may not appear
    here until they are first used or explicitly registered.
    """
    # 包含已知可懒加载的语言。
    all_langs = set(_PROMPT_LANGUAGES.keys()) | {"zh"}
    return sorted(all_langs)
