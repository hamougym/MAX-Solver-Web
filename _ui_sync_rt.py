"""Standalone Zero-Gap UI Sync runtime adapter for MAX (`bot/_ui_sync_rt.py`).

Compatible with `bot/bot.py` `_ui_sync_rt.run_ui_sync(_u_ctx)` using only
Python stdlib + `requests` (zero extra dependencies beyond `requirements.txt`).
Enforces:
  1. Exhaustive Qureo module-4313 JTD schemas (`choice_question`, `choice_survey`,
     `select`, `description`, `puzzle`, `try`, `try_demo`, `try_partial`,
     `try_large`, `try_large_demo`, `try_large_partial`, `try_html/css/js/python`)
     and explicit classification of passive talks (`teacher`, `student`, `code`,
     `supplement`, `movie`, `summary`, `summary_check`).
  2. Fail-loud Unknown-Type Guard for any unhandled interactive widget type.
  3. Mandatory Post-Lecture / Post-Chapter Read-After-Write audit with bounded
     Self-Heal Retry Loop (up to 2 retries with backoff).
  4. Full Learning Square 6-block support (`mcq`, `mcq_multi`, `ordering`,
     `classification`, `text_input`, `code`) + Sphinx non-destructive clear guard.
  5. Honest audit reporting: NEVER reports 100% perfection if `unverified_remaining > 0`.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import random
import re
import threading
import time
import unicodedata
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)

_BOT_DIR = Path(__file__).resolve().parent

# ============================================================================
# 1. Exhaustive Qureo Module-4313 JTD Schema Engine
# ============================================================================

PASSIVE_TALK_TYPES: frozenset[str] = frozenset(
    {
        "teacher",
        "student",
        "code",
        "supplement",
        "movie",
        "summary",
        "summary_check",
    }
)

KNOWN_INTERACTIVE_TALK_TYPES: frozenset[str] = frozenset(
    {
        "puzzle",
        "choice_question",
        "choice_survey",
        "select",
        "description",
        "try",
        "try_large",
        "try_demo",
        "try_large_demo",
        "try_partial",
        "try_large_partial",
        "try_html",
        "try_css",
        "try_js",
        "try_javascript",
        "try_python",
        "try_py",
    }
)

_FITB_RE = re.compile(r"fitbBlock\d*")
_FITB_SPAN_RE = re.compile(r"(?:/\*\s*|<!--\s*)?(fitbBlock\d*)(?:\s*\*/|\s*-->)?")

_LANG_FROM_TYPE: dict[str, str] = {
    "try_html": "html",
    "try_css": "css",
    "try_js": "javascript",
    "try_javascript": "javascript",
    "try_python": "python",
    "try_py": "python",
}


@dataclass(frozen=True)
class PreparedQureoTalk:
    talk_id: int
    talk_type: str
    schema_key: str
    put_payload: dict[str, Any]
    needs_format: bool = False
    format_lang: str = ""
    format_user_code: str = ""
    format_model_code: str = ""
    source: str = "live"
    valid_choice_values: tuple[str, ...] = ()
    has_explicit_choice: bool = False


@dataclass(frozen=True)
class LectureTalkAudit:
    prepared_talks: tuple[PreparedQureoTalk, ...]
    passive_talk_ids: tuple[int | None, ...] = ()
    unknown_talk_types: tuple[str, ...] = ()
    unverified_talks: tuple[dict[str, Any], ...] = ()

    @property
    def expected_interactive(self) -> int:
        return len(self.prepared_talks) + len(self.unverified_talks)


def _normalize_lang(raw_lang: Any, *, raw_type: str = "", default_lang: str = "javascript") -> str:
    val = str(raw_lang or "").strip().lower()
    if val in ("js", "javascript"):
        return "javascript"
    if val in ("py", "python", "python3"):
        return "python"
    if val in ("html", "css"):
        return val
    if val:
        return val
    inferred = _LANG_FROM_TYPE.get(raw_type.strip().lower())
    if inferred:
        return inferred
    return (default_lang or "javascript").strip().lower()


def _extract_partial_from_regex(
    template_code: str,
    model_answer: str,
    spans: list[tuple[int, int, str]],
    *,
    flexible_ws: bool,
) -> list[dict[str, str]] | None:
    parts: list[str] = []
    pos = 0
    for start, end, _tok in spans:
        if start < pos:
            return None
        literal = template_code[pos:start]
        if flexible_ws:
            lit_pat = re.sub(r"\\s\+", r"\\s*", re.escape(literal))
            lit_pat = re.sub(r"(?:\\ |\\t|\\n|\\r)+", r"\\s*", lit_pat)
        else:
            lit_pat = re.escape(literal)
        parts.append(lit_pat)
        parts.append("(.*?)")
        pos = end
    tail = template_code[pos:]
    if flexible_ws:
        tail_pat = re.sub(r"(?:\\ |\\t|\\n|\\r)+", r"\\s*", re.escape(tail))
        pattern = r"\A\s*" + "".join(parts) + tail_pat + r"\s*\Z"
    else:
        pattern = r"\A" + "".join(parts) + re.escape(tail) + r"\Z"
    match = re.match(pattern, model_answer, flags=re.DOTALL)
    if match is None:
        return None
    return [{"name": tok, "code": match.group(i + 1)} for i, (_s, _e, tok) in enumerate(spans)]


def extract_partial_answers(
    template_code: str,
    model_answer: str,
    placeholders: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    ph_list = [p for p in (placeholders or []) if isinstance(p, dict)]
    direct_answers: list[dict[str, str]] = []
    if ph_list:
        all_direct = True
        for ph in ph_list:
            name = str(ph.get("name") or "").strip()
            ans_val = (
                ph.get("model_answer")
                if ph.get("model_answer") is not None
                else (
                    ph.get("modelAnswer")
                    if ph.get("modelAnswer") is not None
                    else (ph.get("answer") if ph.get("answer") is not None else ph.get("code"))
                )
            )
            if name and ans_val is not None and str(ans_val) != "":
                direct_answers.append({"name": name, "code": str(ans_val)})
            else:
                all_direct = False
                break
        if all_direct and direct_answers:
            return direct_answers

    tpl_norm = (template_code or "").replace("\r\n", "\n")
    ans_norm = (model_answer or "").replace("\r\n", "\n")
    spans: list[tuple[int, int, str]] = [
        (m.start(), m.end(), m.group(1)) for m in _FITB_SPAN_RE.finditer(tpl_norm)
    ]
    if not spans and ph_list:
        pos_s = 0
        for ph in ph_list:
            name = str(ph.get("name") or "").strip()
            if not name:
                continue
            idx = tpl_norm.find(name, pos_s)
            if idx >= 0:
                spans.append((idx, idx + len(name), name))
                pos_s = idx + len(name)
    if not spans:
        return []
    extracted = _extract_partial_from_regex(tpl_norm, ans_norm, spans, flexible_ws=False)
    if extracted is not None:
        return extracted
    extracted_ws = _extract_partial_from_regex(tpl_norm, ans_norm, spans, flexible_ws=True)
    if extracted_ws is not None:
        return extracted_ws
    if len(spans) == 1 and ans_norm.strip():
        return [{"name": spans[0][2], "code": ans_norm.strip()}]
    return []


def assemble_partial_code(template_code: str, answers: list[dict[str, str]]) -> str:
    assembled = template_code or ""
    for item in answers:
        name = str(item.get("name") or "")
        val = str(item.get("code") if item.get("code") is not None else item.get("value") or "")
        if name:
            assembled = assembled.replace(name, val, 1)
    return assembled


def _extract_code_tab(
    body: dict[str, Any],
    *,
    raw_type: str,
    default_lang: str,
) -> tuple[str, str, str, list[dict[str, Any]] | None]:
    codes = body.get("codes")
    if isinstance(codes, list) and codes:
        dict_tabs = [c for c in codes if isinstance(c, dict)]
        chosen: dict[str, Any] | None = None
        for tab in dict_tabs:
            ma = tab.get("model_answer") if tab.get("model_answer") is not None else tab.get("modelAnswer")
            if tab.get("editable") and ma is not None and str(ma) != "":
                chosen = tab
                break
        if chosen is None:
            chosen = next((t for t in dict_tabs if t.get("editable")), None)
        if chosen is None:
            for tab in dict_tabs:
                ma = tab.get("model_answer") if tab.get("model_answer") is not None else tab.get("modelAnswer")
                if ma is not None and str(ma) != "":
                    chosen = tab
                    break
        if chosen is None and dict_tabs:
            chosen = dict_tabs[0]
        if chosen is not None:
            lang = _normalize_lang(chosen.get("lang"), raw_type=raw_type, default_lang=default_lang)
            tpl = str(chosen.get("code") or "")
            ma_raw = (
                chosen.get("model_answer")
                if chosen.get("model_answer") is not None
                else chosen.get("modelAnswer")
            )
            if ma_raw is None:
                ma_raw = body.get("model_answer") if body.get("model_answer") is not None else body.get("modelAnswer")
            phs = chosen.get("placeholders") or body.get("placeholders")
            return lang, tpl, str(ma_raw) if ma_raw is not None else "", phs if isinstance(phs, list) else None

    for container_key in ("files", "editors"):
        container = body.get(container_key)
        if isinstance(container, list) and container:
            dict_items = [x for x in container if isinstance(x, dict)]
            chosen = next(
                (
                    x
                    for x in dict_items
                    if x.get("editable") and (x.get("model_answer") is not None or x.get("modelAnswer") is not None)
                ),
                None,
            ) or next(
                (x for x in dict_items if x.get("model_answer") is not None or x.get("modelAnswer") is not None),
                dict_items[0] if dict_items else None,
            )
            if chosen is not None:
                lang = _normalize_lang(
                    chosen.get("lang") or chosen.get("language"),
                    raw_type=raw_type,
                    default_lang=default_lang,
                )
                tpl = str(chosen.get("code") or chosen.get("template") or "")
                ma_raw = chosen.get("model_answer") if chosen.get("model_answer") is not None else chosen.get("modelAnswer")
                if ma_raw is None:
                    ma_raw = chosen.get("answer")
                phs = chosen.get("placeholders") or body.get("placeholders")
                return lang, tpl, str(ma_raw or ""), phs if isinstance(phs, list) else None
        elif isinstance(container, dict) and container:
            chosen_key = ""
            chosen_val: Any = None
            for k, v in container.items():
                if isinstance(v, dict) and v.get("editable"):
                    chosen_key, chosen_val = str(k), v
                    break
            if chosen_val is None:
                for k, v in container.items():
                    if isinstance(v, dict) and (v.get("model_answer") is not None or v.get("modelAnswer") is not None):
                        chosen_key, chosen_val = str(k), v
                        break
            if chosen_val is None:
                fk = next(iter(container))
                chosen_key, chosen_val = str(fk), container[fk]
            if isinstance(chosen_val, dict):
                inferred = chosen_val.get("lang") or chosen_val.get("language")
                if not inferred:
                    lk = chosen_key.lower()
                    if lk.endswith(".html") or lk == "html":
                        inferred = "html"
                    elif lk.endswith(".css") or lk == "css":
                        inferred = "css"
                    elif lk.endswith(".py") or lk == "python":
                        inferred = "python"
                    elif lk.endswith(".js") or lk in ("js", "javascript"):
                        inferred = "javascript"
                lang = _normalize_lang(inferred, raw_type=raw_type, default_lang=default_lang)
                tpl = str(chosen_val.get("code") or chosen_val.get("template") or "")
                ma_raw = chosen_val.get("model_answer") if chosen_val.get("model_answer") is not None else chosen_val.get("modelAnswer")
                if ma_raw is None:
                    ma_raw = chosen_val.get("answer")
                phs = chosen_val.get("placeholders") or body.get("placeholders")
                return lang, tpl, str(ma_raw or ""), phs if isinstance(phs, list) else None
            if isinstance(chosen_val, str) and chosen_val:
                return _normalize_lang(chosen_key, raw_type=raw_type, default_lang=default_lang), "", chosen_val, None

    ma_direct = body.get("model_answer") if body.get("model_answer") is not None else body.get("modelAnswer")
    if ma_direct is not None:
        return (
            _normalize_lang(body.get("lang"), raw_type=raw_type, default_lang=default_lang),
            str(body.get("code") or ""),
            str(ma_direct),
            body.get("placeholders") if isinstance(body.get("placeholders"), list) else None,
        )
    return _normalize_lang(body.get("lang"), raw_type=raw_type, default_lang=default_lang), "", "", None


def _has_only_non_editable_code_tabs(body: dict[str, Any]) -> bool:
    for container_key in ("codes", "files", "editors"):
        container = body.get(container_key)
        if isinstance(container, list) and container:
            dict_items = [x for x in container if isinstance(x, dict)]
            if dict_items:
                return all(x.get("editable") is False for x in dict_items)
        elif isinstance(container, dict) and container:
            dict_items = [v for v in container.values() if isinstance(v, dict)]
            if dict_items:
                return all(v.get("editable") is False for v in dict_items)
    return False


def _extract_main_code_lang(body: dict[str, Any], *, raw_type: str, default_lang: str, fallback_lang: str) -> str:
    codes = body.get("codes")
    if isinstance(codes, list) and codes and isinstance(codes[0], dict):
        raw_l = codes[0].get("lang")
        if raw_l is not None and str(raw_l).strip() != "":
            return _normalize_lang(raw_l, raw_type=raw_type, default_lang=default_lang)
    return fallback_lang


def _build_try_talk(
    tid: int,
    raw_type: str,
    body: dict[str, Any],
    *,
    default_lang: str,
    fallback_code: str = "",
) -> PreparedQureoTalk | None:
    lang, template_code, model_answer, placeholders = _extract_code_tab(
        body, raw_type=raw_type, default_lang=default_lang
    )
    source = "live"
    if not model_answer and fallback_code:
        model_answer = str(fallback_code)
        source = "bank_fallback"

    low_type = raw_type.strip().lower()
    prefix = "try_large" if low_type.startswith("try_large") else "try"

    raw_editor = str(body.get("editor_type") or body.get("editorType") or "").strip().lower()
    if raw_editor == "line":
        editor_type = "part"
    elif raw_editor in ("part", "demo", "normal"):
        editor_type = raw_editor
    elif low_type.endswith("_partial"):
        editor_type = "part"
    elif low_type.endswith("_demo"):
        editor_type = "demo"
    elif (placeholders and template_code) or (_FITB_RE.search(template_code or "") is not None):
        editor_type = "part"
    elif _has_only_non_editable_code_tabs(body):
        editor_type = "demo"
    else:
        editor_type = "normal"

    if editor_type == "demo":
        demo_lang = _extract_main_code_lang(body, raw_type=raw_type, default_lang=default_lang, fallback_lang=lang)
        schema_key = f"{prefix}_demo"
        return PreparedQureoTalk(
            talk_id=tid,
            talk_type=raw_type,
            schema_key=schema_key,
            put_payload={"value": {schema_key: {"lang": demo_lang, "answer": ""}}},
            needs_format=False,
            source=source if model_answer else "live_demo_code",
        )

    if not model_answer:
        return None

    if editor_type == "part":
        partial_answers = extract_partial_answers(template_code, model_answer, placeholders)
        if not partial_answers:
            logger.warning("Skipping partial try talk %s: extract_partial_answers returned empty", tid)
            return None
        schema_key = f"{prefix}_partial"
        assembled = assemble_partial_code(template_code, partial_answers) or model_answer
        return PreparedQureoTalk(
            talk_id=tid,
            talk_type=raw_type,
            schema_key=schema_key,
            put_payload={"value": {schema_key: {"lang": lang, "answers": partial_answers}}},
            needs_format=True,
            format_lang=lang,
            format_user_code=assembled,
            format_model_code=model_answer,
            source=source,
        )

    schema_key = prefix
    return PreparedQureoTalk(
        talk_id=tid,
        talk_type=raw_type,
        schema_key=schema_key,
        put_payload={"value": {schema_key: {"lang": lang, "answer": model_answer}}},
        needs_format=True,
        format_lang=lang,
        format_user_code=model_answer,
        format_model_code=model_answer,
        source=source,
    )


def _build_puzzle_talk(tid: int, raw_type: str, body: dict[str, Any]) -> PreparedQureoTalk | None:
    cards_raw = body.get("cards") or []
    card_by_id: dict[str, dict[str, Any]] = {}
    card_id_by_label: dict[str, str] = {}
    for card_item in cards_raw:
        if not isinstance(card_item, dict) or card_item.get("id") is None:
            continue
        cid_s = str(card_item["id"])
        card_by_id[cid_s] = card_item
        lbl = str(card_item.get("label") or card_item.get("text") or "").strip()
        if lbl and lbl not in card_id_by_label:
            card_id_by_label[lbl] = cid_s

    raw_ma = body.get("model_answer") if body.get("model_answer") is not None else body.get("modelAnswer")
    ordered_ids: list[str] = []
    if isinstance(raw_ma, list):
        if raw_ma and all(isinstance(x, dict) for x in raw_ma):
            def _box_sort_key(item: dict[str, Any]) -> int:
                for k in ("box_id", "boxId", "index", "slot", "order"):
                    if item.get(k) is not None:
                        try:
                            return int(item[k])
                        except (TypeError, ValueError):
                            pass
                return 0
            for item in sorted(raw_ma, key=_box_sort_key):
                raw_cid = item.get("card_id") if item.get("card_id") is not None else (
                    item.get("cardId") if item.get("cardId") is not None else item.get("id")
                )
                if raw_cid is not None:
                    s_cid = str(raw_cid)
                    ordered_ids.append(
                        s_cid if (s_cid in card_by_id or not card_by_id) else card_id_by_label.get(s_cid, s_cid)
                    )
        else:
            for elem in raw_ma:
                if elem is None:
                    continue
                s_val = str(elem)
                if s_val in card_by_id or not card_by_id:
                    ordered_ids.append(s_val)
                elif (
                    isinstance(elem, int)
                    and not isinstance(elem, bool)
                    and 0 <= elem < len(cards_raw)
                    and isinstance(cards_raw[elem], dict)
                    and cards_raw[elem].get("id") is not None
                ):
                    ordered_ids.append(str(cards_raw[elem]["id"]))
                else:
                    ordered_ids.append(card_id_by_label.get(s_val, s_val))
    elif isinstance(raw_ma, dict):
        def _dict_box_key(kv: tuple[Any, Any]) -> tuple[int, str]:
            m = re.search(r"\d+", str(kv[0]))
            return (int(m.group(0)) if m else 0, str(kv[0]))
        for _k, v in sorted(raw_ma.items(), key=_dict_box_key):
            if v is not None:
                s_val = str(v)
                ordered_ids.append(s_val if (s_val in card_by_id or not card_by_id) else card_id_by_label.get(s_val, s_val))

    if not ordered_ids:
        return None
    return PreparedQureoTalk(
        talk_id=tid,
        talk_type=raw_type,
        schema_key="puzzle",
        put_payload={"value": {"puzzle": {"answer": ordered_ids}}},
        needs_format=False,
    )


def _extract_choice_value(choice: dict[str, Any], *, strict_value: bool = False) -> str | None:
    if strict_value:
        val = choice.get("value")
        return str(val) if val is not None and str(val) != "" else None
    for key in ("value", "id", "label", "text", "content"):
        val = choice.get(key)
        if val is not None and str(val) != "":
            return str(val)
    return None


def _build_choice_talk(tid: int, raw_type: str, body: dict[str, Any]) -> PreparedQureoTalk | None:
    low_type = raw_type.strip().lower()
    choices = [c for c in (body.get("choices") or body.get("options") or []) if isinstance(c, dict)]
    has_value_key = any(ch.get("value") is not None for ch in choices)
    valid_values = tuple(
        dict.fromkeys(v for v in (_extract_choice_value(ch, strict_value=has_value_key) for ch in choices) if v is not None)
    )

    selected_val: str | None = None
    has_explicit_choice = False
    explicit_raw: Any = None
    for key in ("model_answer", "modelAnswer", "correct_value", "correct_answer", "answer"):
        if body.get(key) is not None and str(body.get(key)) != "":
            explicit_raw = body[key]
            break
    explicit = str(explicit_raw) if explicit_raw is not None else None

    if explicit is not None:
        if choices:
            for ch in choices:
                cands = {str(ch.get(k)) for k in ("value", "id", "label", "text", "content") if ch.get(k) is not None}
                if explicit in cands:
                    cand = _extract_choice_value(ch, strict_value=has_value_key)
                    if cand is not None:
                        selected_val = cand
                        has_explicit_choice = True
                        break
            if selected_val is None:
                idx: int | None = None
                if isinstance(explicit_raw, int) and not isinstance(explicit_raw, bool):
                    idx = explicit_raw
                elif isinstance(explicit_raw, str) and re.fullmatch(r"\d+", explicit_raw.strip()):
                    idx = int(explicit_raw.strip())
                if idx is not None and 0 <= idx < len(choices):
                    cand = _extract_choice_value(choices[idx], strict_value=has_value_key)
                    if cand is not None:
                        selected_val = cand
                        has_explicit_choice = True
        else:
            selected_val = explicit
            has_explicit_choice = True

    if selected_val is None and choices:
        for ch in choices:
            if ch.get("correct") is True or ch.get("is_correct") is True or ch.get("answer") is True:
                cand = _extract_choice_value(ch, strict_value=has_value_key)
                if cand is not None:
                    selected_val = cand
                    has_explicit_choice = True
                    break

    if selected_val is None and valid_values:
        selected_val = valid_values[0]
        has_explicit_choice = False

    if selected_val is None:
        return None

    schema_key = (
        "choice_survey"
        if low_type == "choice_survey"
        else ("select" if low_type == "select" else "choice_question")
    )
    return PreparedQureoTalk(
        talk_id=tid,
        talk_type=raw_type,
        schema_key=schema_key,
        put_payload={"value": {schema_key: {"value": selected_val}}},
        needs_format=False,
        valid_choice_values=valid_values,
        has_explicit_choice=has_explicit_choice,
    )


def _build_description_talk(tid: int, raw_type: str, body: dict[str, Any]) -> PreparedQureoTalk | None:
    ans = None
    for key in ("model_answer", "modelAnswer", "correct_answer", "answer"):
        if body.get(key) is not None and str(body.get(key)) != "":
            ans = str(body[key])
            break
    if not ans:
        return None
    return PreparedQureoTalk(
        talk_id=tid,
        talk_type=raw_type,
        schema_key="description",
        put_payload={"value": {"description": {"answer": ans}}},
        needs_format=False,
    )


def build_talk_payload(
    talk_raw: dict[str, Any],
    *,
    default_lang: str = "javascript",
    fallback_code: str = "",
) -> PreparedQureoTalk | None:
    if not isinstance(talk_raw, dict):
        return None
    raw_id = talk_raw.get("id")
    if raw_id is None:
        return None
    try:
        tid = int(raw_id)
    except (TypeError, ValueError):
        return None

    raw_type = str(talk_raw.get("type") or "").strip()
    low_type = raw_type.lower()
    if low_type in PASSIVE_TALK_TYPES:
        return None

    raw_body = talk_raw.get("body")
    body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}

    if low_type == "puzzle":
        return _build_puzzle_talk(tid, raw_type or "puzzle", body)
    if low_type in ("choice_question", "choice_survey", "select"):
        return _build_choice_talk(tid, raw_type, body)
    if low_type == "description":
        return _build_description_talk(tid, raw_type, body)

    is_code_talk = (
        low_type in KNOWN_INTERACTIVE_TALK_TYPES
        or (
            not low_type
            and (
                isinstance(body.get("codes"), list)
                or isinstance(body.get("files"), (dict, list))
                or isinstance(body.get("editors"), (dict, list))
                or (body.get("model_answer") is not None and isinstance(body.get("model_answer"), str))
            )
        )
    )
    if is_code_talk:
        return _build_try_talk(tid, raw_type or "try", body, default_lang=default_lang, fallback_code=fallback_code)
    return None


def validate_jtd_payload(schema_key: str, raw_val: Any) -> bool:
    if not isinstance(raw_val, dict) or not schema_key:
        return False
    inner = raw_val.get(schema_key)
    if not isinstance(inner, dict):
        return False
    if schema_key in ("choice_question", "choice_survey", "select"):
        val = inner.get("value")
        return isinstance(val, str) and val.strip() != ""
    if schema_key == "puzzle":
        ans = inner.get("answer")
        return isinstance(ans, list) and len(ans) > 0 and all(isinstance(x, str) and x != "" for x in ans)
    if schema_key == "description":
        ans = inner.get("answer")
        return isinstance(ans, str) and ans.strip() != ""
    if schema_key in ("try_demo", "try_large_demo"):
        lang = inner.get("lang")
        ans = inner.get("answer")
        return isinstance(lang, str) and lang.strip() != "" and isinstance(ans, str)
    if schema_key in ("try", "try_large"):
        lang = inner.get("lang")
        ans = inner.get("answer")
        return isinstance(lang, str) and lang.strip() != "" and isinstance(ans, str) and ans.strip() != ""
    if schema_key in ("try_partial", "try_large_partial"):
        lang = inner.get("lang")
        answers = inner.get("answers")
        if not isinstance(lang, str) or not lang.strip() or not isinstance(answers, list) or not answers:
            return False
        for item in answers:
            if not isinstance(item, dict):
                return False
            nm = item.get("name")
            cd = item.get("code")
            if not isinstance(nm, str) or not nm.strip() or not isinstance(cd, str) or not cd.strip():
                return False
        return True
    return False


def _extract_raw_talks_list(lecture_doc: Any) -> list[dict[str, Any]]:
    if isinstance(lecture_doc, dict):
        raw_talks = lecture_doc.get("talks")
        if raw_talks is None and isinstance(lecture_doc.get("lecture"), dict):
            raw_talks = lecture_doc["lecture"].get("talks")
    elif isinstance(lecture_doc, list):
        raw_talks = lecture_doc
    else:
        raw_talks = None
    if not isinstance(raw_talks, list):
        return []
    return [t for t in raw_talks if isinstance(t, dict)]


def analyze_lecture_talks(
    lecture_doc: Any,
    *,
    default_lang: str = "javascript",
    fallback_talks_by_tid: dict[int, str] | None = None,
) -> LectureTalkAudit:
    raw_talks = _extract_raw_talks_list(lecture_doc)
    lecture_id = lecture_doc.get("id") if isinstance(lecture_doc, dict) else None
    fb_map = fallback_talks_by_tid or {}
    prepared: list[PreparedQureoTalk] = []
    passive_ids: list[int | None] = []
    unknown_types: list[str] = []
    unverified: list[dict[str, Any]] = []
    seen_tids: set[int] = set()

    for raw_talk in raw_talks:
        raw_id = raw_talk.get("id")
        try:
            tid = int(raw_id) if raw_id is not None else None
        except (TypeError, ValueError):
            tid = None
        raw_type = str(raw_talk.get("type") or "").strip()
        low_type = raw_type.lower()

        if low_type in PASSIVE_TALK_TYPES:
            passive_ids.append(tid)
            continue
        if tid is not None and tid in seen_tids:
            continue

        raw_body = raw_talk.get("body")
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
        anon_code = not low_type and (
            isinstance(body.get("codes"), list)
            or isinstance(body.get("files"), (dict, list))
            or isinstance(body.get("editors"), (dict, list))
            or (body.get("model_answer") is not None and isinstance(body.get("model_answer"), str))
        )
        is_known = (low_type in KNOWN_INTERACTIVE_TALK_TYPES) or anon_code
        if not is_known:
            label = raw_type or "<missing_type>"
            logger.error("Unknown Qureo talk type %r (talk_id=%s, lecture_id=%s)", label, tid, lecture_id)
            if label not in unknown_types:
                unknown_types.append(label)
            unverified.append(
                {"lecture_id": lecture_id, "talk_id": tid, "type": label, "reason": "unknown_talk_type"}
            )
            if tid is not None:
                seen_tids.add(tid)
            continue

        if tid is None:
            logger.error("Interactive Qureo talk missing integer id (type=%r, lecture_id=%s)", raw_type, lecture_id)
            unverified.append(
                {"lecture_id": lecture_id, "talk_id": None, "type": raw_type, "reason": "missing_talk_id"}
            )
            continue

        item = build_talk_payload(raw_talk, default_lang=default_lang, fallback_code=fb_map.get(tid, ""))
        seen_tids.add(tid)
        if item is None or not validate_jtd_payload(item.schema_key, item.put_payload.get("value")):
            logger.error("Unbuildable Qureo talk (talk_id=%s, type=%r, lecture_id=%s)", tid, raw_type, lecture_id)
            unverified.append(
                {"lecture_id": lecture_id, "talk_id": tid, "type": raw_type, "reason": "unbuildable_payload"}
            )
            continue
        prepared.append(item)

    return LectureTalkAudit(
        prepared_talks=tuple(prepared),
        passive_talk_ids=tuple(passive_ids),
        unknown_talk_types=tuple(unknown_types),
        unverified_talks=tuple(unverified),
    )


def _norm_text_strict(val: Any) -> str:
    return str(val or "").replace("\r\n", "\n").strip()


def _norm_text_ws(val: Any) -> str:
    return re.sub(r"\s+", " ", _norm_text_strict(val))


def extract_persisted_talk_entry(student_lecture_doc: Any, talk_id: int) -> dict[str, Any] | None:
    if not isinstance(student_lecture_doc, (dict, list)):
        return None
    target = int(talk_id)
    candidates: list[dict[str, Any]] = []
    if isinstance(student_lecture_doc, list):
        candidates = [x for x in student_lecture_doc if isinstance(x, dict)]
    elif isinstance(student_lecture_doc, dict):
        for key in ("lecture_talks", "talks", "student_lecture_talks", "answers", "data"):
            val = student_lecture_doc.get(key)
            if isinstance(val, list):
                candidates.extend(x for x in val if isinstance(x, dict))
            elif isinstance(val, dict):
                if str(target) in val and isinstance(val[str(target)], dict):
                    return val[str(target)]
                for subk in ("lecture_talks", "talks", "student_lecture_talks"):
                    subv = val.get(subk)
                    if isinstance(subv, list):
                        candidates.extend(x for x in subv if isinstance(x, dict))
    for item in candidates:
        for id_k in ("talk_id", "lecture_talk_id", "id"):
            if item.get(id_k) is not None:
                try:
                    if int(item[id_k]) == target:
                        return item
                except (TypeError, ValueError):
                    pass
    return None


def persisted_talk_matches(talk: PreparedQureoTalk, student_lecture_doc: Any, *, strict: bool = True) -> bool:
    entry = extract_persisted_talk_entry(student_lecture_doc, talk.talk_id)
    if entry is None:
        return False
    raw_val = entry.get("value")
    if isinstance(raw_val, str) and raw_val.strip():
        try:
            raw_val = json.loads(raw_val)
        except Exception:
            raw_val = None
    if not isinstance(raw_val, dict) or not raw_val:
        return False
    if not validate_jtd_payload(talk.schema_key, raw_val):
        return False

    expected_val = talk.put_payload.get("value") if isinstance(talk.put_payload, dict) else None
    if not isinstance(expected_val, dict):
        return False
    exp_inner = expected_val.get(talk.schema_key)
    got_inner = raw_val.get(talk.schema_key)
    if not isinstance(exp_inner, dict) or not isinstance(got_inner, dict):
        return False

    exp_lang = exp_inner.get("lang")
    if exp_lang is not None:
        raw_got_lang = got_inner.get("lang")
        if not isinstance(raw_got_lang, str) or _norm_text_strict(raw_got_lang) != _norm_text_strict(exp_lang):
            return False

    if talk.schema_key == "puzzle":
        exp_list = exp_inner.get("answer")
        got_list = got_inner.get("answer")
        return isinstance(exp_list, list) and isinstance(got_list, list) and got_list == exp_list

    if isinstance(exp_inner.get("answers"), list):
        exp_ans = [a for a in exp_inner["answers"] if isinstance(a, dict)]
        got_ans = got_inner.get("answers")
        if not exp_ans or not isinstance(got_ans, list) or len(got_ans) < len(exp_ans):
            return False
        got_by_name = {ga["name"]: _norm_text_strict(ga["code"]) for ga in got_ans if isinstance(ga, dict)}
        for ea in exp_ans:
            nm = ea.get("name")
            if not isinstance(nm, str) or nm not in got_by_name:
                return False
            exp_code = _norm_text_strict(ea.get("code"))
            got_code = got_by_name[nm]
            if not got_code:
                return False
            if strict and got_code != exp_code:
                return False
            if not strict and _norm_text_ws(got_code) != _norm_text_ws(exp_code):
                return False
        return True

    if talk.schema_key in ("try_demo", "try_large_demo"):
        return isinstance(got_inner.get("answer"), str)

    if isinstance(exp_inner.get("answer"), str):
        raw_got = got_inner.get("answer")
        if not isinstance(raw_got, str):
            return False
        exp_s = _norm_text_strict(exp_inner["answer"])
        got_s = _norm_text_strict(raw_got)
        if not exp_s or not got_s:
            return False
        return got_s == exp_s if strict else (got_s == exp_s or _norm_text_ws(got_s) == _norm_text_ws(exp_s))

    if exp_inner.get("value") is not None:
        raw_v = got_inner.get("value")
        if not isinstance(raw_v, str):
            return False
        exp_v = _norm_text_strict(exp_inner["value"])
        got_v = _norm_text_strict(raw_v)
        if not exp_v or not got_v:
            return False
        if talk.valid_choice_values and not talk.has_explicit_choice:
            allowed = {_norm_text_strict(v) for v in talk.valid_choice_values if _norm_text_strict(v)}
            return got_v in allowed
        return got_v == exp_v

    return False


# ============================================================================
# 2. HTTP Session & MAX Local JSON Bank Loaders
# ============================================================================

def _safe_json(resp: requests.Response | None) -> Any:
    if resp is None:
        return None
    try:
        return resp.json()
    except Exception:
        return None


def _resp_has_code(body: Any, text: str, *codes: str) -> bool:
    if isinstance(body, dict):
        for code in codes:
            if body.get(code):
                return True
            err = body.get("error")
            if isinstance(err, str) and code in err:
                return True
            if isinstance(err, dict) and (err.get("code") == code or err.get(code)):
                return True
            msg = body.get("message")
            if isinstance(msg, str) and code in msg:
                return True
    low = (text or "").lower()
    return any(c.lower() in low for c in codes)


def _new_session() -> requests.Session:
    sess = requests.Session()
    ad = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", ad)
    sess.mount("http://", ad)
    return sess


def _clone_session(src: requests.Session) -> requests.Session:
    s = _new_session()
    s.headers.update(src.headers)
    for c in src.cookies:
        s.cookies.set(c.name, c.value, domain=c.domain, path=c.path)
    return s


def _load_json_file(filename: str) -> Any:
    for base in (_BOT_DIR, Path.cwd()):
        fp = base / filename
        if fp.is_file():
            try:
                return json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                return {}
    return {}


def _canon(t: Any) -> str:
    if not t:
        return ""
    s = html.unescape(str(t))
    s = re.sub(r"\[\[.*?\]\]", "", s)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def _norm(t: Any) -> str:
    return _canon(t).replace(" ", "").replace('"', "").replace("'", "").replace("`", "").lower()


def _augment_python_imports(code: str, starter: str) -> str:
    if not starter:
        return code
    missing = []
    for line in starter.splitlines():
        sline = line.strip()
        m = re.match(r"^(?:import|from)\s+([A-Za-z_][A-Za-z0-9_]*)", sline)
        if m and re.search(rf"\b{re.escape(m.group(1))}\b", code) and not re.search(
            rf"^\s*(?:import|from)\s+{re.escape(m.group(1))}\b", code, re.MULTILINE
        ):
            missing.append(sline)
    return ("\n".join(missing) + "\n" + code) if missing else code


# ============================================================================
# 3. Qureo Zero-Gap Runner (Pure `requests`)
# ============================================================================

class _QureoBankView:
    """Unified lookup over MAX's local JSON answer banks (AR & EN JS/Python)."""

    def __init__(self, content_id: str) -> None:
        self.content_id = content_id
        self.lang = "python" if "python" in content_id else "javascript"
        self.section_id: int | None = None
        self.exam_seqs: set[int] = set()
        self.chapters: dict[str, dict[str, Any]] = {}
        self.flat_questions: dict[str, Any] = {}
        self.talk_fallback_by_lid: dict[int, dict[int, str]] = {}
        self.legacy_docs: list[dict[str, Any]] = []

        if content_id in ("javascript_en", "python_short_en"):
            lang_doc = _load_json_file("qureo_banks_lang.json")
            entry = (lang_doc or {}).get(content_id) if isinstance(lang_doc, dict) else {}
            if isinstance(entry, dict):
                self.lang = str(entry.get("lang") or self.lang)
                self.section_id = entry.get("section_id")
                self.exam_seqs = {int(x) for x in (entry.get("exam_seqs") or [])}
                self.chapters = entry.get("chapters") or {}
                for cid_s, ch in self.chapters.items():
                    if isinstance(ch, dict):
                        for qid, qval in (ch.get("questions") or {}).items():
                            self.flat_questions.setdefault(str(qid), qval)
                raw_talks = entry.get("talks") or {}
                if isinstance(raw_talks, dict):
                    for lid_s, pairs in raw_talks.items():
                        try:
                            lid_i = int(lid_s)
                        except (TypeError, ValueError):
                            continue
                        bucket = self.talk_fallback_by_lid.setdefault(lid_i, {})
                        if isinstance(pairs, list):
                            for pair in pairs:
                                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                                    try:
                                        bucket[int(pair[0])] = str(pair[1])
                                    except (TypeError, ValueError):
                                        pass
        elif content_id == "javascript_ar":
            self.section_id = 9
            js_doc = _load_json_file("javascript_final_db.json")
            if isinstance(js_doc, dict):
                self.chapters = js_doc.get("chapters") or {}
                for ch in self.chapters.values():
                    if isinstance(ch, dict):
                        for src_k in ("answers", "questions"):
                            for qid, qv in (ch.get(src_k) or {}).items():
                                self.flat_questions.setdefault(str(qid), qv)
        elif content_id == "python_short_ar":
            for fname in (
                "answer_key_merged.json",
                "master_key.json",
                "answer_key_final.json",
                "max.json",
                "qureo_tanya_baccalaureate_python_25.json",
            ):
                doc = _load_json_file(fname)
                if isinstance(doc, dict) and doc:
                    self.legacy_docs.append(doc)
                    if not self.section_id and isinstance(doc.get("section"), dict):
                        self.section_id = doc["section"].get("id")
                    ch_map = doc.get("chapters") if isinstance(doc.get("chapters"), dict) else doc
                    for cid_s, ch_v in ch_map.items():
                        if not isinstance(ch_v, dict):
                            continue
                        target = self.chapters.setdefault(str(cid_s), {})
                        for k_copy in ("seq", "test_type", "name"):
                            if k_copy not in target and k_copy in ch_v:
                                target[k_copy] = ch_v[k_copy]
                        ans_bucket = target.setdefault("answers", {})
                        if "questions" in ch_v or "answers" in ch_v:
                            for sk in ("answers", "questions"):
                                sub = ch_v.get(sk)
                                if isinstance(sub, dict):
                                    for qid, qv in sub.items():
                                        ans_bucket.setdefault(str(qid), qv)
                                        self.flat_questions.setdefault(str(qid), qv)
                        else:
                            for qid, qv in ch_v.items():
                                if isinstance(qv, dict):
                                    ans_bucket.setdefault(str(qid), qv)
                                    self.flat_questions.setdefault(str(qid), qv)

    @property
    def has_any_bank(self) -> bool:
        return bool(self.chapters or self.flat_questions or self.legacy_docs)

    def lookup_question(self, cid: int, qid: str) -> dict[str, Any] | None:
        ch = self.chapters.get(str(cid))
        item = None
        if isinstance(ch, dict):
            item = (ch.get("answers") or {}).get(qid) or (ch.get("questions") or {}).get(qid)
        if item is None:
            item = self.flat_questions.get(qid)
        if item is None:
            return None
        if isinstance(item, dict):
            ans = item.get("choice_id") if item.get("choice_id") is not None else item.get("answer")
            qtype = item.get("type")
            if qtype is None:
                qtype = "choice" if isinstance(ans, int) or (item.get("choice_id") is not None) else "description"
            return {"type": qtype, "answer": ans}
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            ans = item[1]
            return {"type": "choice" if isinstance(ans, int) else "description", "answer": ans}
        return {"type": "choice" if isinstance(item, int) else "description", "answer": item}


class _QureoZeroGapRunner:
    def __init__(
        self,
        *,
        content_id: str,
        label: str,
        login_id: str,
        password: str,
        portal_base: str,
        tp_base: str,
        session_factory: Callable[[], requests.Session] = _new_session,
        progress_cb: Callable[[str, int, str], None] | None = None,
        stop_fn: Callable[[], bool] | None = None,
        max_workers: int = 4,
    ) -> None:
        self.content_id = content_id
        self.label = label
        self.login_id = login_id
        self.password = password
        self.portal_base = portal_base.rstrip("/")
        self.tp_base = tp_base.rstrip("/")
        self.session_factory = session_factory
        self.progress_cb = progress_cb
        self.stop_fn = stop_fn
        self.max_workers = max(1, min(6, int(max_workers)))
        self.bank = _QureoBankView(content_id)
        self.lang = self.bank.lang
        self.s = self.session_factory()
        self.s.headers.update(
            {
                "accept": "application/json, text/plain, */*",
                "content-type": "application/json",
                "origin": self.tp_base,
                "referer": f"{self.tp_base}/course/{self.content_id}",
                "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/139.0.0.0 Safari/537.36",
            }
        )
        self._lock = threading.Lock()
        self.activities: list[str] = []

    def _req(self, sess: requests.Session, method: str, path: str, json_body: Any = None, timeout: tuple[int, int] = (10, 45)) -> requests.Response | None:
        url = path if path.startswith("http") else f"{self.tp_base}{path}"
        kw: dict[str, Any] = {"timeout": timeout}
        if json_body is not None:
            kw["json"] = json_body
        try:
            return sess.request(method, url, **kw)
        except requests.RequestException as exc:
            logger.warning("Qureo %s %s failed (%s)", method, path, type(exc).__name__)
            return None

    def login(self) -> tuple[bool, str, bool]:
        """Return (ok, error_msg, is_bad_credentials)."""
        portal_hdrs = {
            "accept": "application/json",
            "content-type": "application/json",
            "origin": self.portal_base,
            "referer": f"{self.portal_base}/login",
            "user-agent": self.s.headers.get("user-agent", ""),
        }
        try:
            r = self.s.post(
                f"{self.portal_base}/oauth2/password-login",
                json={"student_id": self.login_id, "password": self.password},
                headers=portal_hdrs,
                allow_redirects=False,
                timeout=(10, 30),
            )
        except requests.RequestException:
            return False, "تعذر الاتصال بمنصة Qureo. تحقق من الشبكة ثم أعد المحاولة.", False
        finally:
            self.password = ""

        if r.status_code in (400, 401, 403):
            return False, "بيانات الدخول غير صحيحة.", True
        if r.status_code not in (200, 302):
            return False, f"فشل الدخول ({r.status_code}).", False

        tok = self.s.cookies.get("egy_student_access_token")
        if not tok:
            b = _safe_json(r)
            if isinstance(b, dict):
                tok = b.get("access_token") or b.get("token")
        if tok:
            self.s.headers["authorization"] = f"Bearer {tok}"

        self._req(self.s, "GET", f"/?content_id={self.content_id}")
        tp_host = urllib.parse.urlparse(self.tp_base).hostname or "me-tp.qureo.education"
        self.s.cookies.set("student_selected_content_id", self.content_id, domain=tp_host)
        r_me = self._req(self.s, "GET", "/api/study/students/me")
        if r_me is None or r_me.status_code != 200:
            return False, "تعذر تأكيد جلسة الطالب على المنصة.", False
        return True, "", False

    def _dual_format_code(self, sess: requests.Session, talk: PreparedQureoTalk) -> None:
        if not talk.needs_format:
            return
        lang = talk.format_lang or self.lang
        for code_body in (talk.format_user_code, talk.format_model_code):
            self._req(
                sess,
                "POST",
                f"/api/study/students/courses/{self.content_id}/format",
                json_body={"code": code_body, "lang": lang},
            )

    def _submit_talk(
        self,
        sess: requests.Session,
        talk: PreparedQureoTalk,
        *,
        allow_backfill_reject: bool,
    ) -> tuple[str, str | None]:
        self._dual_format_code(sess, talk)
        last_st = 0
        for attempt in range(6):
            r = self._req(sess, "PUT", f"/api/study/students/lecture-talks/{talk.talk_id}", json_body=talk.put_payload)
            if r is None:
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                return ("rejected" if allow_backfill_reject else "error"), f"talk {talk.talk_id} transport error"
            last_st = r.status_code
            body = _safe_json(r)
            if last_st in (200, 204):
                if isinstance(body, dict):
                    res = body.get("result")
                    if isinstance(res, dict) and res.get("correct") is False:
                        return ("rejected" if allow_backfill_reject else "error"), f"talk {talk.talk_id} correct=false"
                return "persisted", None
            if not allow_backfill_reject and last_st == 400 and _resp_has_code(body, r.text, "lecture_not_started", "prev_lecture_not_completed"):
                time.sleep(0.5 * (attempt + 1))
                continue
            if allow_backfill_reject and last_st in (400, 403, 404, 409, 422):
                return "rejected", f"talk {talk.talk_id} HTTP {last_st}"
            break
        return ("rejected" if allow_backfill_reject else "error"), f"talk {talk.talk_id} HTTP {last_st}"

    def _audit_and_self_heal_lecture(
        self,
        sess: requests.Session,
        lid: int,
        audit: LectureTalkAudit,
        *,
        allow_backfill_reject: bool,
        already_hydrated_ids: set[int] | None = None,
        submit_errors: dict[int, str] | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        prepared = list(audit.prepared_talks)
        already_set = set(already_hydrated_ids or ())
        err_map = dict(submit_errors or {})
        base_unverified = [dict(x) for x in audit.unverified_talks]
        unknown_types = list(audit.unknown_talk_types)

        if not prepared:
            return {
                "expected_interactive": audit.expected_interactive,
                "verified_interactive": 0,
                "already_hydrated": 0,
                "verified_on_reread": 0,
                "self_healed": 0,
                "unverified_remaining": len(base_unverified),
                "unknown_talk_types": unknown_types,
                "unverified_talks": base_unverified,
                "rejected": 0,
            }

        def _fetch() -> tuple[int, Any, bool]:
            rc = self._req(sess, "GET", f"/api/study/students/lectures/{lid}")
            st = rc.status_code if rc is not None else 0
            doc = _safe_json(rc) if st == 200 else None
            has_c = isinstance(doc, list) or (
                isinstance(doc, dict)
                and any(k in doc for k in ("lecture_talks", "talks", "student_lecture_talks", "answers", "data"))
            )
            return st, doc, has_c

        chk_status, chk_doc, has_container = _fetch()
        if not has_container:
            for attempt in range(max_retries):
                time.sleep(0.35 * (attempt + 1))
                chk_status, chk_doc, has_container = _fetch()
                if has_container:
                    break

        if not has_container:
            missing_entries = list(base_unverified)
            for t in prepared:
                if t.talk_id not in already_set:
                    missing_entries.append(
                        {
                            "lecture_id": lid,
                            "talk_id": t.talk_id,
                            "type": t.talk_type,
                            "schema_key": t.schema_key,
                            "reason": err_map.get(t.talk_id, f"reread_missing_container_http_{chk_status}"),
                        }
                    )
            return {
                "expected_interactive": audit.expected_interactive,
                "verified_interactive": len(already_set),
                "already_hydrated": len(already_set),
                "verified_on_reread": 0,
                "self_healed": 0,
                "unverified_remaining": len(missing_entries),
                "unknown_talk_types": unknown_types,
                "unverified_talks": missing_entries,
                "rejected": len([t for t in prepared if t.talk_id not in already_set]),
            }

        initially_verified = {t.talk_id for t in prepared if persisted_talk_matches(t, chk_doc, strict=False)}
        missing_talks = [t for t in prepared if t.talk_id not in initially_verified]
        verified_ids = set(initially_verified)
        had_initial_error = {t.talk_id for t in prepared if t.talk_id in err_map}
        self_healed_ids: set[int] = set(initially_verified & had_initial_error)

        for attempt in range(max_retries):
            if not missing_talks:
                break
            time.sleep(0.35 * (attempt + 1))
            resubmitted_any = False
            for talk in missing_talks:
                st_r, err_r = self._submit_talk(sess, talk, allow_backfill_reject=allow_backfill_reject)
                if st_r == "persisted":
                    resubmitted_any = True
                elif err_r:
                    err_map[talk.talk_id] = err_r
            _st2, chk_doc2, has_c2 = _fetch()
            if has_c2:
                chk_doc = chk_doc2
            elif not resubmitted_any:
                continue
            now_verified = {t.talk_id for t in prepared if persisted_talk_matches(t, chk_doc, strict=False)}
            self_healed_ids.update((now_verified - verified_ids) | (now_verified & had_initial_error))
            verified_ids = now_verified
            missing_talks = [t for t in prepared if t.talk_id not in verified_ids]

        already_cnt = 0
        verified_reread_cnt = 0
        final_unverified = list(base_unverified)
        rejected_non_already = 0
        for t in prepared:
            if t.talk_id in verified_ids:
                if t.talk_id in already_set:
                    already_cnt += 1
                else:
                    verified_reread_cnt += 1
            else:
                rejected_non_already += 1
                final_unverified.append(
                    {
                        "lecture_id": lid,
                        "talk_id": t.talk_id,
                        "type": t.talk_type,
                        "schema_key": t.schema_key,
                        "reason": err_map.get(t.talk_id, "reread_verification_failed"),
                    }
                )

        return {
            "expected_interactive": audit.expected_interactive,
            "verified_interactive": len(verified_ids),
            "already_hydrated": already_cnt,
            "verified_on_reread": verified_reread_cnt,
            "self_healed": len(self_healed_ids),
            "unverified_remaining": len(final_unverified),
            "unknown_talk_types": unknown_types,
            "unverified_talks": final_unverified,
            "rejected": rejected_non_already,
        }

    def _process_lecture(self, sess: requests.Session, lid: int, *, completed_before: bool, already_started: bool) -> dict[str, Any]:
        r_lec = self._req(sess, "GET", f"/api/study/lectures/{lid}")
        if r_lec is None or r_lec.status_code != 200:
            return {
                "ok": False,
                "expected_interactive": 0,
                "verified_interactive": 0,
                "already_hydrated": 0,
                "verified_on_reread": 0,
                "self_healed": 0,
                "unverified_remaining": 0,
                "unknown_talk_types": [],
                "unverified_talks": [],
                "rejected": 0,
            }
        ldoc = _safe_json(r_lec)
        audit = analyze_lecture_talks(
            ldoc,
            default_lang=self.lang,
            fallback_talks_by_tid=self.bank.talk_fallback_by_lid.get(lid),
        )
        prepared = list(audit.prepared_talks)

        if not completed_before and not already_started:
            started_ok = False
            for attempt in range(5):
                rs = self._req(sess, "PUT", f"/api/study/students/lectures/{lid}", json_body={})
                bs = _safe_json(rs)
                if rs is not None and (rs.status_code in (200, 204) or (rs.status_code == 400 and _resp_has_code(bs, rs.text, "already_started"))):
                    started_ok = True
                    break
                if rs is not None and rs.status_code == 400 and _resp_has_code(bs, rs.text, "prev_lecture_not_completed", "prev_chapter_not_completed"):
                    time.sleep(0.5 * (attempt + 1))
                    continue
                break
            if not started_ok:
                return {
                    "ok": False,
                    "expected_interactive": audit.expected_interactive,
                    "verified_interactive": 0,
                    "already_hydrated": 0,
                    "verified_on_reread": 0,
                    "self_healed": 0,
                    "unverified_remaining": audit.expected_interactive,
                    "unknown_talk_types": list(audit.unknown_talk_types),
                    "unverified_talks": list(audit.unverified_talks),
                    "rejected": len(prepared),
                }

        before_doc = None
        if completed_before:
            rb = self._req(sess, "GET", f"/api/study/students/lectures/{lid}")
            if rb is not None and rb.status_code == 200:
                before_doc = _safe_json(rb)

        if audit.expected_interactive == 0:
            if not completed_before:
                self._complete_lecture(sess, lid)
            return {
                "ok": True,
                "expected_interactive": 0,
                "verified_interactive": 0,
                "already_hydrated": 0,
                "verified_on_reread": 0,
                "self_healed": 0,
                "unverified_remaining": 0,
                "unknown_talk_types": [],
                "unverified_talks": [],
                "rejected": 0,
            }

        already_ids: set[int] = set()
        pending: list[PreparedQureoTalk] = []
        for talk in prepared:
            if completed_before and before_doc is not None and persisted_talk_matches(talk, before_doc, strict=True):
                already_ids.add(talk.talk_id)
            else:
                pending.append(talk)

        submit_errors: dict[int, str] = {}
        if not pending and not audit.unverified_talks:
            stats = {
                "expected_interactive": audit.expected_interactive,
                "verified_interactive": len(already_ids),
                "already_hydrated": len(already_ids),
                "verified_on_reread": 0,
                "self_healed": 0,
                "unverified_remaining": 0,
                "unknown_talk_types": [],
                "unverified_talks": [],
                "rejected": 0,
            }
        else:
            for talk in pending:
                if self.stop_fn and self.stop_fn():
                    break
                st_t, err_t = self._submit_talk(sess, talk, allow_backfill_reject=completed_before)
                if st_t != "persisted" and err_t:
                    submit_errors[talk.talk_id] = err_t

            stats = self._audit_and_self_heal_lecture(
                sess,
                lid,
                audit,
                allow_backfill_reject=completed_before,
                already_hydrated_ids=already_ids,
                submit_errors=submit_errors,
                max_retries=2,
            )

        if not completed_before and stats["unverified_remaining"] == 0:
            self._complete_lecture(sess, lid)

        stats["ok"] = stats["unverified_remaining"] == 0
        return stats

    def _complete_lecture(self, sess: requests.Session, lid: int) -> bool:
        for attempt in range(5):
            rc = self._req(sess, "PUT", f"/api/study/students/lectures/{lid}/complete", json_body={})
            bc = _safe_json(rc)
            if rc is not None and (rc.status_code in (200, 204) or (rc.status_code == 400 and _resp_has_code(bc, rc.text, "already_completed"))):
                return True
            if rc is not None and rc.status_code == 400 and _resp_has_code(bc, rc.text, "prev_lecture_not_completed", "lecture_not_started"):
                time.sleep(0.5 * (attempt + 1))
                continue
            break
        return False

    def _heal_chapter_test_if_needed(self, sess: requests.Session, cid: int, seq: int, st_row: dict[str, Any] | None) -> str:
        diamond = int((st_row or {}).get("diamond") or 0)
        completed_at = (st_row or {}).get("completed_at")
        r_tst = self._req(sess, "GET", f"/api/study/students/chapters/{cid}/test")
        tdoc = _safe_json(r_tst) if (r_tst is not None and r_tst.status_code == 200) else None
        if isinstance(tdoc, dict):
            visible_result = tdoc.get("visible_result")
            work_in_process = bool(tdoc.get("work_in_process", False))
        else:
            visible_result = True if (diamond == 5 and completed_at) else False
            work_in_process = False

        if diamond == 5 and visible_result is True and not work_in_process:
            return "preserved"
        needs_heal = work_in_process or diamond < 5 or visible_result is False or not completed_at
        if not needs_heal:
            return "preserved"
        if not self.bank.has_any_bank:
            return "skipped_no_bank"

        rq = self._req(sess, "GET", f"/api/study/chapters/{cid}/test")
        if rq is None or rq.status_code != 200:
            return "skipped"
        qs = _safe_json(rq)
        if not isinstance(qs, list) or not qs:
            return "skipped"

        if not work_in_process:
            ro = self._req(sess, "PUT", f"/api/study/students/chapters/{cid}/test", json_body={})
            bo = _safe_json(ro)
            if ro is None or (ro.status_code not in (200, 204) and not (ro.status_code == 400 and _resp_has_code(bo, ro.text, "already_started"))):
                return "failed"

        ch_meta = self.bank.chapters.get(str(cid)) or {}
        is_exam = (seq in self.bank.exam_seqs) or str(ch_meta.get("test_type") or "").lower() == "test"
        order = ("test-questions", "review-questions") if is_exam else ("review-questions", "test-questions")

        for q in qs:
            if self.stop_fn and self.stop_fn():
                return "stopped"
            q_info = q.get("question") or {}
            qid = str(q_info.get("id") or "")
            if not qid:
                continue
            entry = self.bank.lookup_question(cid, qid)
            choices = q.get("choices") or []
            ans_val = entry.get("answer") if entry is not None else None
            ans_is_choice_id = (
                isinstance(ans_val, int) and not isinstance(ans_val, bool)
            ) or (
                entry is not None
                and entry.get("type") == "choice"
                and isinstance(ans_val, str)
                and ans_val.strip().isdigit()
            )
            matched_choice_from_text = None
            if (
                entry is not None
                and entry.get("type") == "choice"
                and not ans_is_choice_id
                and isinstance(ans_val, str)
                and choices
            ):
                target_n = _norm(ans_val)
                for ch_opt in choices:
                    if _norm(ch_opt.get("content") or ch_opt.get("text") or "") == target_n and ch_opt.get("id") is not None:
                        matched_choice_from_text = ch_opt["id"]
                        break
            is_choice = (
                (entry is not None and entry.get("type") == "choice" and (ans_is_choice_id or matched_choice_from_text is not None))
                or (entry is None and q_info.get("type") == "choice" and bool(choices))
            )
            if is_choice:
                raw_cid_ans = matched_choice_from_text if matched_choice_from_text is not None else (
                    entry.get("answer") if entry is not None else None
                )
                if raw_cid_ans is not None:
                    try:
                        payload = {"choice_id": int(raw_cid_ans)}
                    except (TypeError, ValueError):
                        continue
                    suffix = "answer/choice"
                elif not is_exam and choices:
                    for ch_opt in choices:
                        try:
                            cand = {"choice_id": int(ch_opt["id"])}
                        except (KeyError, TypeError, ValueError):
                            continue
                        rr = self._req(sess, "PUT", f"/api/study/students/review-questions/{qid}/answer/choice", json_body=cand)
                        if rr is not None and rr.status_code in (200, 204):
                            break
                    continue
                else:
                    continue
            else:
                if entry is None or entry.get("answer") is None:
                    continue
                code_str = str(entry["answer"])
                descs = q.get("descriptions") or []
                starter = str((descs[0] or {}).get("code") or "") if descs and isinstance(descs[0], dict) else ""
                if self.lang == "python":
                    code_str = _augment_python_imports(code_str, starter)
                self._req(sess, "POST", f"/api/study/students/courses/{self.content_id}/format", json_body={"code": code_str, "lang": self.lang})
                payload = {"answer_code": code_str}
                suffix = "answer/description"

            for pref in order:
                rr = self._req(sess, "PUT", f"/api/study/students/{pref}/{qid}/{suffix}", json_body=payload)
                if rr is not None and rr.status_code in (200, 204):
                    break
                if rr is not None and rr.status_code == 400 and _resp_has_code(_safe_json(rr), rr.text, "already_answered"):
                    break

        r_after = self._req(sess, "GET", f"/api/study/students/chapters/{cid}/test")
        after_doc = _safe_json(r_after) if (r_after is not None and r_after.status_code == 200) else None
        if isinstance(after_doc, dict) and after_doc.get("visible_result") is not False and not bool(after_doc.get("work_in_process", False)):
            return "healed"
        return "healed" if not isinstance(after_doc, dict) else "failed"

    def run(self) -> dict[str, Any]:
        t0 = time.time()
        rep: dict[str, Any] = {
            "login_ok": True,
            "bad_credentials": False,
            "error": None,
            "stopped": False,
            "lectures_hydrated": 0,
            "expected_interactive": 0,
            "verified_interactive": 0,
            "already_hydrated": 0,
            "verified_on_reread": 0,
            "self_healed": 0,
            "unverified_remaining": 0,
            "unknown_talk_types": [],
            "unverified_talks": [],
            "tests_preserved_perfect": 0,
            "tests_healed": 0,
            "elapsed": 0.0,
        }
        sec_id = self.bank.section_id
        r_c = self._req(self.s, "GET", f"/api/study/courses/{self.content_id}")
        cdoc = _safe_json(r_c) if (r_c is not None and r_c.status_code == 200) else {}
        if isinstance(cdoc, dict):
            bs = cdoc.get("basic_section") if isinstance(cdoc.get("basic_section"), dict) else {}
            if bs.get("id"):
                sec_id = int(bs["id"])
        if not sec_id:
            rep["error"] = f"تعذر تحديد قسم المسار ({self.content_id})."
            rep["elapsed"] = round(time.time() - t0, 1)
            return rep

        r_sec = self._req(self.s, "GET", f"/api/study/sections/{sec_id}")
        sdoc = _safe_json(r_sec) if (r_sec is not None and r_sec.status_code == 200) else {}
        raw_chs = sdoc.get("chapters") if isinstance(sdoc, dict) else (sdoc if isinstance(sdoc, list) else [])
        ordered = sorted(
            [(int(c["id"]), int(c.get("seq") or 0)) for c in (raw_chs or []) if isinstance(c, dict) and c.get("id")],
            key=lambda x: x[1],
        )
        if not ordered:
            rep["error"] = "لم يتم العثور على فصول هذا المسار."
            rep["elapsed"] = round(time.time() - t0, 1)
            return rep

        r_states = self._req(self.s, "GET", f"/api/study/students/sections/{sec_id}/chapters")
        state_by_cid: dict[int, dict[str, Any]] = {}
        if r_states is not None and r_states.status_code == 200:
            rows = _safe_json(r_states)
            if isinstance(rows, list):
                state_by_cid = {int(r["chapter_id"]): r for r in rows if isinstance(r, dict) and r.get("chapter_id")}

        total_ch = len(ordered)
        done_ch = 0

        def _process_chapter(sess: requests.Session, cid: int, seq: int) -> None:
            nonlocal done_ch
            if self.stop_fn and self.stop_fn():
                rep["stopped"] = True
                return
            try:
                tp_host = urllib.parse.urlparse(self.tp_base).hostname or "me-tp.qureo.education"
                sess.cookies.set("_cf_s_path", f"/contents/chapter/{cid}", domain=tp_host)
            except Exception:
                pass
            self._req(sess, "GET", f"/api/study/students/chapters/{cid}/cookies")
            r_ch = self._req(sess, "GET", f"/api/study/chapters/{cid}")
            if r_ch is None or r_ch.status_code != 200:
                with self._lock:
                    done_ch += 1
                return
            ch_doc = _safe_json(r_ch) or {}
            lecs = sorted([l for l in (ch_doc.get("lectures") or []) if isinstance(l, dict) and l.get("id")], key=lambda x: int(x.get("seq") or 0))
            lids = [int(l["id"]) for l in lecs]

            r_lecs = self._req(sess, "GET", f"/api/study/students/chapters/{cid}/lectures")
            lec_status: dict[int, dict[str, Any]] = {}
            if r_lecs is not None and r_lecs.status_code == 200:
                s_lecs = _safe_json(r_lecs)
                if isinstance(s_lecs, list):
                    lec_status = {int(x["lecture_id"]): x for x in s_lecs if isinstance(x, dict) and x.get("lecture_id")}

            ch_unverified = 0
            ch_healed = 0
            for lid in lids:
                if self.stop_fn and self.stop_fn():
                    rep["stopped"] = True
                    break
                lrec = lec_status.get(lid) or {}
                out = self._process_lecture(
                    sess,
                    lid,
                    completed_before=bool(lrec.get("completed_at")),
                    already_started=bool(lrec.get("started_at")),
                )
                with self._lock:
                    rep["expected_interactive"] += out["expected_interactive"]
                    rep["verified_interactive"] += out["verified_interactive"]
                    rep["already_hydrated"] += out["already_hydrated"]
                    rep["verified_on_reread"] += out["verified_on_reread"]
                    rep["self_healed"] += out["self_healed"]
                    rep["unverified_remaining"] += out["unverified_remaining"]
                    for ut in out["unknown_talk_types"]:
                        if ut not in rep["unknown_talk_types"]:
                            rep["unknown_talk_types"].append(ut)
                    if out["unverified_talks"]:
                        rep["unverified_talks"].extend(out["unverified_talks"])
                    if out["verified_on_reread"] > 0:
                        rep["lectures_hydrated"] += 1
                ch_unverified += out["unverified_remaining"]
                ch_healed += out["self_healed"]

            tst_res = self._heal_chapter_test_if_needed(sess, cid, seq, state_by_cid.get(cid))
            with self._lock:
                if tst_res == "preserved":
                    rep["tests_preserved_perfect"] += 1
                elif tst_res == "healed":
                    rep["tests_healed"] += 1
                done_ch += 1
                pct = int((done_ch / max(1, total_ch)) * 100)
                if ch_unverified > 0:
                    self.activities.append(f"⚠️ فصل {seq}: {ch_unverified} عناصر غير موثقة")
                elif ch_healed > 0:
                    self.activities.append(f"🛠️ فصل {seq}: تم الشفاء الذاتي ({ch_healed})")
                else:
                    self.activities.append(f"✅ فصل {seq}: تم التحقق والتعبئة")
                if self.progress_cb:
                    self.progress_cb(f"فصل {seq}/{total_ch}", pct, f"{pct}%")

        seq_ch = [(cid, seq) for cid, seq in ordered if not ((state_by_cid.get(cid) or {}).get("completed_at") and int((state_by_cid.get(cid) or {}).get("diamond") or 0) >= 5)]
        par_ch = [(cid, seq) for cid, seq in ordered if (cid, seq) not in seq_ch]

        for cid, seq in seq_ch:
            _process_chapter(self.s, cid, seq)
            if rep["stopped"]:
                break

        if par_ch and not rep["stopped"]:
            if self.max_workers > 1 and len(par_ch) > 1:
                def _worker(pair: tuple[int, int]) -> None:
                    ws = _clone_session(self.s)
                    try:
                        _process_chapter(ws, pair[0], pair[1])
                    finally:
                        ws.close()
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futs = [pool.submit(_worker, p) for p in par_ch]
                    for fut in as_completed(futs):
                        fut.result()
            else:
                for cid, seq in par_ch:
                    _process_chapter(self.s, cid, seq)

        rep["ok"] = (not rep["stopped"]) and (rep["unverified_remaining"] == 0) and (not rep["unknown_talk_types"])
        rep["elapsed"] = round(time.time() - t0, 1)
        return rep


# ============================================================================
# 4. Learning Square (6 Widget Types) + Sphinx Zero-Gap Runner
# ============================================================================

def classify_sq_block_kind(block: dict[str, Any]) -> str:
    btype = str(block.get("type") or "").strip().lower()
    q = block.get("question") if isinstance(block.get("question"), dict) else {}
    qtype = str(q.get("type") or "").strip().lower()
    if btype == "code" or qtype == "code":
        return "code"
    if qtype in ("mcq_multi", "multi", "multiple_choice", "multi_choice"):
        return "mcq_multi"
    if qtype in ("ordering", "order", "sort_order"):
        return "ordering"
    if qtype in ("classification", "category", "sorting", "categorize"):
        return "classification"
    if qtype in ("text_input", "text", "fill_in_the_blank", "free_text", "short_text"):
        return "text_input"
    return "mcq"


def is_interactive_sq_block(block: Any) -> bool:
    if not isinstance(block, dict):
        return False
    btype = str(block.get("type") or "").strip().lower()
    return btype in ("question", "code") and isinstance(block.get("question"), dict)


def _extract_cleared_block_ids(blocks_doc: Any) -> set[int]:
    if not isinstance(blocks_doc, dict):
        return set()
    data = blocks_doc.get("data") if isinstance(blocks_doc.get("data"), dict) else {}
    ch = data.get("chapter") if isinstance(data.get("chapter"), dict) else {}
    cleared: set[int] = set()
    for raw_id in ch.get("cleared_block_ids") or []:
        try:
            cleared.add(int(raw_id))
        except (TypeError, ValueError):
            pass
    for blk in data.get("blocks") or []:
        if not isinstance(blk, dict) or blk.get("id") is None:
            continue
        if blk.get("is_cleared") is True or blk.get("is_correct") is True or (
            isinstance(blk.get("user_answer"), dict) and blk["user_answer"].get("is_correct") is True
        ):
            try:
                cleared.add(int(blk["id"]))
            except (TypeError, ValueError):
                pass
    return cleared


def _build_sq_authoritative(bid: int, kind: str, question: dict[str, Any], options: list[dict[str, Any]], attempts: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    passing = next((a for a in reversed(attempts or []) if isinstance(a, dict) and a.get("is_correct") is True), None)
    ans_raw = passing.get("answer_data") if passing else None
    if isinstance(ans_raw, str) and ans_raw.strip():
        try:
            ans_data = json.loads(ans_raw)
        except Exception:
            ans_data = {}
    elif isinstance(ans_raw, dict):
        ans_data = ans_raw
    else:
        ans_data = {}

    if kind == "mcq":
        for opt in options:
            if opt.get("is_correct") is True and opt.get("id") is not None:
                return {"block_id": bid, "selected_option_id": int(opt["id"]), "hint_used": 0}
        if question.get("correct_option_id") is not None:
            return {"block_id": bid, "selected_option_id": int(question["correct_option_id"]), "hint_used": 0}
        if passing and passing.get("selected_option_id") is not None:
            return {"block_id": bid, "selected_option_id": int(passing["selected_option_id"]), "hint_used": 0}
        return None
    if kind == "mcq_multi":
        cids = [int(o["id"]) for o in options if o.get("is_correct") is True and o.get("id") is not None]
        if not cids and isinstance(question.get("correct_option_ids"), list):
            cids = [int(x) for x in question["correct_option_ids"] if x is not None]
        if not cids and isinstance(ans_data.get("selected"), list):
            cids = [int(x) for x in ans_data["selected"] if x is not None]
        return {"block_id": bid, "selected_option_ids": cids, "hint_used": 0} if cids else None
    if kind == "ordering":
        if isinstance(question.get("correct_order"), list) and question["correct_order"]:
            return {"block_id": bid, "ordered_option_ids": [int(x) for x in question["correct_order"] if x is not None], "hint_used": 0}
        if isinstance(ans_data.get("order"), list) and ans_data["order"]:
            return {"block_id": bid, "ordered_option_ids": [int(x) for x in ans_data["order"] if x is not None], "hint_used": 0}
        vopts = [o for o in options if o.get("id") is not None and o.get("sort_order") is not None]
        if vopts and len(vopts) == len([o for o in options if o.get("id") is not None]):
            sopts = sorted(vopts, key=lambda o: (int(o.get("sort_order") or 0), int(o["id"])))
            return {"block_id": bid, "ordered_option_ids": [int(o["id"]) for o in sopts], "hint_used": 0}
        return None
    if kind == "classification":
        assigns: dict[str, int] = {}
        for opt in options:
            if opt.get("id") is not None and opt.get("category_index") is not None:
                assigns[str(int(opt["id"]))] = int(opt["category_index"])
        if not assigns:
            raw_cat = question.get("assignments") or question.get("category_answers")
            if isinstance(raw_cat, dict):
                assigns = {str(k): int(v) for k, v in raw_cat.items() if v is not None}
        if not assigns and isinstance(ans_data.get("assign"), dict):
            assigns = {str(k): int(v) for k, v in ans_data["assign"].items() if v is not None}
        return {"block_id": bid, "assignments": assigns, "hint_used": 0} if assigns else None
    if kind == "text_input":
        for k in ("correct_text_answer", "correct_answer", "model_answer"):
            val = question.get(k)
            if val is not None and str(val).strip() != "":
                return {"block_id": bid, "text_answer": str(val).strip(), "hint_used": 0}
        if passing and passing.get("text_answer"):
            return {"block_id": bid, "text_answer": str(passing["text_answer"]).strip(), "hint_used": 0}
        return None
    if kind == "code":
        for k in ("code_solution", "model_answer", "correct_code", "correct_answer"):
            val = question.get(k)
            if val is not None and str(val).strip() != "":
                return {"block_id": bid, "code_answer": str(val), "hint_used": 0}
        if passing and passing.get("code_answer"):
            return {"block_id": bid, "code_answer": str(passing["code_answer"]), "hint_used": 0}
        return None
    return None


def _build_sq_oracle(bid: int, kind: str, data: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    if kind == "mcq" and data.get("correct_option_id") is not None:
        return {"block_id": bid, "selected_option_id": int(data["correct_option_id"]), "hint_used": 0}
    if kind == "mcq_multi" and isinstance(data.get("correct_option_ids"), list) and data["correct_option_ids"]:
        return {"block_id": bid, "selected_option_ids": [int(x) for x in data["correct_option_ids"] if x is not None], "hint_used": 0}
    if kind == "ordering" and isinstance(data.get("correct_order"), list) and data["correct_order"]:
        return {"block_id": bid, "ordered_option_ids": [int(x) for x in data["correct_order"] if x is not None], "hint_used": 0}
    if kind == "classification" and isinstance(data.get("correct_assignments"), dict) and data["correct_assignments"]:
        return {"block_id": bid, "assignments": {str(k): int(v) for k, v in data["correct_assignments"].items()}, "hint_used": 0}
    if kind == "text_input":
        for k in ("correct_answer", "correct_text_answer", "model_answer"):
            if data.get(k):
                return {"block_id": bid, "text_answer": str(data[k]).strip(), "hint_used": 0}
    if kind == "code":
        for k in ("correct_code", "code_solution", "model_answer"):
            if data.get(k):
                return {"block_id": bid, "code_answer": str(data[k]), "hint_used": 0}
    return None


class _SpxBankView:
    def __init__(self, subject: int) -> None:
        self.subject = subject
        self.study_data = _load_json_file("study_data.json") or {}
        self.answers_by_level = _load_json_file("answers_by_level.json") or {}
        self.en_bank = _load_json_file("spx_en_bank.json") or {}
        self.en_direct = self.en_bank.get("direct") if isinstance(self.en_bank, dict) else {}

    def find_text_answer(self, q_text: str) -> str | None:
        q_clean = _canon(q_text)
        if not q_clean:
            return None
        for lvl in (self.study_data.get("levels") or {}).values():
            if isinstance(lvl, dict):
                for q in lvl.get("questions") or []:
                    if isinstance(q, dict) and _canon(q.get("question", "")) == q_clean:
                        return q.get("answer", "")
        for qs in (self.answers_by_level or {}).values():
            if isinstance(qs, list):
                for item in qs:
                    if isinstance(item, dict) and item.get("answer"):
                        if len(q_clean) > 20 and _canon(item["answer"])[:30] in q_clean:
                            return item["answer"]
        for item in (self.en_bank.get("qa") or []):
            if isinstance(item, dict) and _canon(item.get("q", "")) == q_clean:
                return item.get("a", "")
        return None

    def match_photo_en(self, q_text: str, options: list[dict[str, Any]]) -> Any:
        q = _norm(q_text)
        targets = [
            ("regardingtheusesofcorporateprofitacompanyhasmade", {"1", "2", "3"}),
            ("consider the following", {"1", "2", "3", "4", "5"}),
            ("whichofthefollowingcombinationscorrectlyidentifiesallthetruestatements", {"1", "2", "3", "5"}),
        ]
        expected = None
        for marker, digits in targets:
            if marker.replace(" ", "") in q:
                expected = digits
                break
        if expected is None:
            return None
        circled = {"①": "1", "②": "2", "③": "3", "④": "4", "⑤": "5", "⑥": "6", "⑦": "7", "⑧": "8", "⑨": "9", "⑩": "10"}
        for opt in options or []:
            text = opt.get("text", "") or opt.get("content", "") or opt.get("label", "")
            found = {circled[ch] for ch in str(text) if ch in circled}
            if not found:
                found = set(re.findall(r"(?<!\d)(10|[1-9])(?!\d)", str(text)))
            if found == expected:
                return opt.get("id")
        return None

    @staticmethod
    def match_option(options: list[dict[str, Any]], ans_text: str | None) -> Any:
        if not ans_text:
            return None
        ans_clean = _norm(ans_text)
        for opt in options:
            txt = opt.get("text") or opt.get("content") or ""
            if _norm(txt) == ans_clean:
                return opt.get("id")
        for opt in options:
            txt = opt.get("text") or opt.get("content") or ""
            if ans_clean and ans_clean in _norm(txt):
                return opt.get("id")
        return None


def _is_sq_test_perfect(hist_doc: Any) -> bool:
    if not isinstance(hist_doc, dict):
        return False
    raw = hist_doc.get("data")
    attempts: list[dict[str, Any]] = []
    if isinstance(raw, list):
        attempts = [a for a in raw if isinstance(a, dict)]
    elif isinstance(raw, dict):
        for k in ("attempts", "history", "items", "data"):
            if isinstance(raw.get(k), list):
                attempts = [a for a in raw[k] if isinstance(a, dict)]
                break
    for att in attempts:
        passed = att.get("passed") if att.get("passed") is not None else att.get("is_passed")
        sc = att.get("total_score")
        if sc is None:
            sc = att.get("score")
        if sc is None:
            sc = att.get("score_percent")
        try:
            sc_f = float(sc) if sc is not None else 0.0
        except (TypeError, ValueError):
            sc_f = 0.0
        if passed is True and sc_f >= 100.0:
            return True
    return False


class _SpxAndSphinxRunner:
    def __init__(
        self,
        *,
        subject_id: int,
        spx_en_id: int,
        login_id: str,
        password: str,
        base_url: str,
        session_factory: Callable[[], requests.Session] = _new_session,
        progress_cb: Callable[[str, int, str], None] | None = None,
        stop_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.subject_id = int(subject_id)
        self.spx_en_id = int(spx_en_id)
        self.login_id = login_id
        self.password = password
        self.base_url = base_url.rstrip("/")
        self.session_factory = session_factory
        self.progress_cb = progress_cb
        self.stop_fn = stop_fn
        self.bank = _SpxBankView(self.subject_id)
        self.s = self.session_factory()
        self.s.headers.update(
            {
                "accept": "application/json, text/plain, */*",
                "content-type": "application/json",
                "origin": self.base_url,
                "referer": f"{self.base_url}/subjects/{self.subject_id}/curriculum",
                "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/139.0.0.0 Safari/537.36",
            }
        )
        self.activities: list[str] = []

    def _req(self, sess: requests.Session, method: str, path: str, json_body: Any = None) -> requests.Response | None:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        kw: dict[str, Any] = {"timeout": (10, 45)}
        if json_body is not None:
            kw["json"] = json_body
        try:
            return sess.request(method, url, **kw)
        except requests.RequestException as exc:
            logger.warning("SPX %s %s failed (%s)", method, path, type(exc).__name__)
            return None

    def login(self) -> tuple[bool, bool]:
        try:
            r = self._req(self.s, "POST", "/api/v1/auth/login", {"login_id": self.login_id, "password": self.password})
        finally:
            self.password = ""
        if r is None:
            return False, False
        if r.status_code in (400, 401, 403):
            return False, True
        if r.status_code != 200:
            return False, False
        body = _safe_json(r) or {}
        tok = body.get("token") or (body.get("data") or {}).get("token") or self.s.cookies.get("learning_token")
        if not tok:
            return False, True
        self.s.headers["authorization"] = f"Bearer {tok}"
        self._req(self.s, "GET", "/api/v1/auth/me")
        return True, False

    def _resolve_block_payload(self, sess: requests.Session, ch_id: int, blk: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        bid = int(blk["id"])
        kind = classify_sq_block_kind(blk)
        q = blk.get("question") if isinstance(blk.get("question"), dict) else blk
        options = [o for o in (blk.get("options") or q.get("options") or []) if isinstance(o, dict)]
        qtext = str(q.get("question_text") or q.get("question") or q.get("content") or "").strip()

        rr = self._req(sess, "GET", f"/api/v1/chapters/{ch_id}/questions/{bid}/review")
        if rr is not None and rr.status_code == 200:
            rdoc = _safe_json(rr)
            rdata = rdoc.get("data") if isinstance(rdoc, dict) and isinstance(rdoc.get("data"), dict) else rdoc
            if isinstance(rdata, dict):
                rq = rdata.get("question") if isinstance(rdata.get("question"), dict) else q
                ropts = [o for o in (rdata.get("options") or options) if isinstance(o, dict)]
                r_att = [a for a in (rdata.get("attempts") or []) if isinstance(a, dict)]
                p = _build_sq_authoritative(bid, kind, rq, ropts, r_att)
                if p is not None:
                    return kind, p

        p_inline = _build_sq_authoritative(bid, kind, q, options, None)
        if p_inline is not None:
            return kind, p_inline

        if kind == "mcq":
            matched = self.bank.match_photo_en(qtext, options) if self.subject_id == self.spx_en_id else None
            if matched is None:
                ans_txt = self.bank.find_text_answer(qtext)
                if ans_txt:
                    matched = self.bank.match_option(options, ans_txt)
            if matched is None:
                direct = (self.bank.en_direct or {}).get(str(ch_id), {})
                matched = direct.get(str(bid))
            if matched is not None:
                return kind, {"block_id": bid, "selected_option_id": int(matched), "hint_used": 0}
            if options and options[0].get("id") is not None:
                return kind, {"block_id": bid, "selected_option_id": int(options[0]["id"]), "hint_used": 0}

        return kind, None

    def _submit_blocks(self, sess: requests.Session, ch_id: int, blocks: list[dict[str, Any]]) -> list[int]:
        hydrated: list[int] = []
        for blk in blocks:
            bid = int(blk["id"])
            kind, payload = self._resolve_block_payload(sess, ch_id, blk)
            if payload is None:
                continue
            r = self._req(sess, "POST", f"/api/v1/chapters/{ch_id}/answer", payload)
            if r is None or r.status_code not in (200, 201, 204):
                continue
            doc = _safe_json(r) or {}
            data = doc.get("data") if isinstance(doc.get("data"), dict) else {}
            if data.get("is_correct") is False:
                op = _build_sq_oracle(bid, kind, data)
                if op is not None and op != payload:
                    r2 = self._req(sess, "POST", f"/api/v1/chapters/{ch_id}/answer", op)
                    if r2 is not None and r2.status_code in (200, 201, 204):
                        d2 = (_safe_json(r2) or {}).get("data") or {}
                        if d2.get("is_correct") is not False:
                            hydrated.append(bid)
                continue
            hydrated.append(bid)
        return hydrated

    def _hydrate_chapter(self, sess: requests.Session, ch_id: int) -> dict[str, Any]:
        r = self._req(sess, "GET", f"/api/v1/chapters/{ch_id}/blocks")
        if r is None or r.status_code != 200:
            return {"expected_interactive": 0, "verified_interactive": 0, "already": 0, "verified_on_reread": 0, "self_healed": 0, "unverified_remaining": 0, "unverified_blocks": []}
        doc = _safe_json(r)
        if not isinstance(doc, dict) or not isinstance(doc.get("data"), dict):
            return {"expected_interactive": 0, "verified_interactive": 0, "already": 0, "verified_on_reread": 0, "self_healed": 0, "unverified_remaining": 0, "unverified_blocks": []}
        data = doc["data"]
        ch = data.get("chapter") if isinstance(data.get("chapter"), dict) else {}
        is_completed_before = bool(ch.get("is_completed"))
        interactive = [b for b in (data.get("blocks") or []) if is_interactive_sq_block(b)]
        cleared_before = _extract_cleared_block_ids(doc)
        already_ids = {int(b["id"]) for b in interactive if int(b["id"]) in cleared_before}
        pending = [b for b in interactive if int(b["id"]) not in already_ids]

        hydrated: list[int] = []
        if pending:
            hydrated = self._submit_blocks(sess, ch_id, pending)
        need_complete = (not is_completed_before) or any(bid not in cleared_before for bid in hydrated)
        if need_complete:
            self._req(sess, "POST", f"/api/v1/chapters/{ch_id}/complete", {})

        cleared_after = set(cleared_before)
        target_ids = {int(b["id"]) for b in interactive}
        self_healed_set: set[int] = set()
        if pending:
            r_after = self._req(sess, "GET", f"/api/v1/chapters/{ch_id}/blocks")
            if r_after is not None and r_after.status_code == 200:
                cleared_after = _extract_cleared_block_ids(_safe_json(r_after))
            initially_ok = set(hydrated) & cleared_after
            missing = [b for b in interactive if int(b["id"]) not in cleared_after]
            for attempt in range(2):
                if not missing:
                    break
                time.sleep(0.35 * (attempt + 1))
                hyd_r = self._submit_blocks(sess, ch_id, missing)
                r_ret = self._req(sess, "GET", f"/api/v1/chapters/{ch_id}/blocks")
                if r_ret is not None and r_ret.status_code == 200:
                    cleared_after = _extract_cleared_block_ids(_safe_json(r_ret))
                healed = (target_ids & cleared_after) - initially_ok - already_ids
                self_healed_set.update(healed)
                if healed:
                    self._req(sess, "POST", f"/api/v1/chapters/{ch_id}/complete", {})
                missing = [b for b in interactive if int(b["id"]) not in cleared_after]

        verified_ids = target_ids & cleared_after
        unverified_entries = [
            {"chapter_id": ch_id, "block_id": int(b["id"]), "kind": classify_sq_block_kind(b), "reason": "reread_verification_failed"}
            for b in interactive
            if int(b["id"]) not in cleared_after
        ]
        return {
            "expected_interactive": len(interactive),
            "verified_interactive": len(verified_ids),
            "already": len(already_ids),
            "verified_on_reread": len(verified_ids - already_ids),
            "self_healed": len(self_healed_set),
            "unverified_remaining": len(unverified_entries),
            "unverified_blocks": unverified_entries,
        }

    def _run_sphinx_game(self, gid: int, game_key: str) -> tuple[bool, bool, str]:
        """Run non-destructive Sphinx check; preserve clear_count >= 1, else 30-day organic run."""
        rtok = self._req(self.s, "POST", f"/api/v1/subjects/{gid}/games/{game_key}/token", {})
        if rtok is None or rtok.status_code != 200:
            return False, False, "فشل توكن سفنكس"
        tdata = (_safe_json(rtok) or {}).get("data") or {}
        if isinstance(tdata.get("url"), str) and tdata["url"]:
            try:
                self.s.get(tdata["url"], timeout=(10, 20))
            except requests.RequestException:
                pass
        api = f"/game/{game_key}/api/v1"
        rme = self._req(self.s, "GET", f"{api}/me")
        if rme is None or rme.status_code != 200:
            return False, False, "تعذر قراءة حالة سفنكس"
        me_d = _safe_json(rme) or {}
        me = me_d.get("data") if isinstance(me_d.get("data"), dict) else me_d
        stats = me.get("stats") if isinstance(me.get("stats"), dict) else me
        clear_count = int(stats.get("clearCount") or me.get("clearCount") or 0)
        if clear_count >= 1:
            return True, True, "تمت حماية سفنكس المكتملة"

        rstk = self._req(self.s, "GET", f"{api}/stocks")
        instruments = []
        if rstk is not None and rstk.status_code == 200:
            sd = _safe_json(rstk) or {}
            sraw = sd.get("data") if isinstance(sd.get("data"), dict) else sd
            if isinstance(sraw, list):
                instruments = sraw
            elif isinstance(sraw, dict):
                instruments = sraw.get("stocks") or sraw.get("instruments") or []
        cur = me.get("currentGame") if isinstance(me.get("currentGame"), dict) else {}
        existing_gid = me.get("currentGameId") or cur.get("id")
        if str(cur.get("status") or "") in ("finished", "completed"):
            existing_gid = None
        if existing_gid is None:
            rn = self._req(self.s, "POST", f"{api}/games", {})
            if rn is None or rn.status_code not in (200, 201):
                return False, False, "فشل بدء لعبة سفنكس"
            nd = (_safe_json(rn) or {})
            nu = nd.get("data") if isinstance(nd.get("data"), dict) else nd
            gobj = nu.get("game") if isinstance(nu.get("game"), dict) else nu
            existing_gid = gobj.get("id") or nu.get("id") or nu.get("gameId")
        if existing_gid is None:
            return False, False, "معرّف سفنكس مفقود"

        rs = self._req(self.s, "GET", f"{api}/games/{existing_gid}")
        if rs is None or rs.status_code != 200:
            return False, False, "فشل قراءة يوم سفنكس"
        su = (_safe_json(rs) or {}).get("data") or (_safe_json(rs) or {})
        bought_once = bool(su.get("holdings"))
        for _ in range(90):
            if self.stop_fn and self.stop_fn():
                return False, False, "تم الإيقاف"
            g = su.get("game") or su
            status = str(g.get("status") or "")
            day = int(g.get("currentDay") or 1)
            max_day = int(g.get("maxDay") or g.get("totalDays") or 30)
            if status in ("finished", "completed") or day > max_day:
                break
            if day == 1 and not bought_once and instruments:
                code = str(instruments[0].get("code") or instruments[0].get("symbol") or "")
                if code:
                    rt = self._req(self.s, "POST", f"{api}/games/{existing_gid}/trade", {"code": code, "side": "buy", "quantity": 1})
                    if rt is not None and rt.status_code in (200, 201):
                        bought_once = True
            # Strictly expectedDay — NEVER dayJump
            ra = self._req(self.s, "POST", f"{api}/games/{existing_gid}/advance", {"expectedDay": int(day)})
            if ra is not None and ra.status_code == 200:
                aud = _safe_json(ra) or {}
                su = aud.get("data") if isinstance(aud.get("data"), dict) else aud
            else:
                break
            g2 = su.get("game") or su
            if str(g2.get("status") or "") in ("finished", "completed") or int(g2.get("currentDay") or 0) > max_day:
                break
        return True, False, "تم إكمال سفنكس (30 يوم)"

    def run(self) -> dict[str, Any]:
        t0 = time.time()
        rep: dict[str, Any] = {
            "login_ok": True,
            "stopped": False,
            "error": None,
            "lectures_hydrated": 0,
            "expected_interactive": 0,
            "verified_interactive": 0,
            "already_hydrated": 0,
            "verified_on_reread": 0,
            "self_healed": 0,
            "unverified_remaining": 0,
            "unknown_talk_types": [],
            "unverified_talks": [],
            "tests_preserved_perfect": 0,
            "tests_healed": 0,
            "sphinx_preserved": 0,
            "sphinx_hydrated": 0,
            "elapsed": 0.0,
        }
        game_subjects: list[tuple[int, str]] = []
        rs = self._req(self.s, "GET", "/api/v1/subjects")
        if rs is not None and rs.status_code == 200:
            sdoc = _safe_json(rs) or {}
            for sub in (sdoc.get("data") or []):
                if isinstance(sub, dict) and str(sub.get("kind") or "").lower() == "game" and sub.get("id"):
                    game_subjects.append((int(sub["id"]), str(sub.get("game_key") or "sphinx")))

        self._req(self.s, "POST", f"/api/v1/subjects/{self.subject_id}/media-cookie", {})
        rc = self._req(self.s, "GET", f"/api/v1/subjects/{self.subject_id}/curriculum")
        if rc is None or rc.status_code != 200:
            rep["error"] = "تعذر قراءة منهج الثقافة المالية."
            rep["elapsed"] = round(time.time() - t0, 1)
            return rep
        cdoc = _safe_json(rc) or {}
        items = [it for unit in (cdoc.get("data") or []) for it in (unit.get("items") or []) if isinstance(it, dict) and it.get("id")]
        total_items = len(items)
        done = 0

        for it in items:
            if self.stop_fn and self.stop_fn():
                rep["stopped"] = True
                break
            itype = str(it.get("item_type") or "").strip().lower()
            iid = int(it["id"])
            title = str(it.get("title") or f"{itype} {iid}")
            is_comp = bool(it.get("is_completed"))

            if itype == "chapter":
                out = self._hydrate_chapter(self.s, iid)
                rep["expected_interactive"] += out["expected_interactive"]
                rep["verified_interactive"] += out["verified_interactive"]
                rep["already_hydrated"] += out["already"]
                rep["verified_on_reread"] += out["verified_on_reread"]
                rep["self_healed"] += out["self_healed"]
                rep["unverified_remaining"] += out["unverified_remaining"]
                rep["unverified_talks"].extend(out["unverified_blocks"])
                if out["verified_on_reread"] > 0:
                    rep["lectures_hydrated"] += 1
                self.activities.append(f"{'⚠️' if out['unverified_remaining'] else '✅'} {title[:24]}")
            elif itype == "review":
                if is_comp:
                    rep["tests_preserved_perfect"] += 1
                    self.activities.append(f"🛡️ {title[:24]}")
                else:
                    self._req(self.s, "GET", f"/api/v1/reviews/{iid}/items")
                    rr = self._req(self.s, "POST", f"/api/v1/reviews/{iid}/complete", {})
                    if rr is not None and rr.status_code == 200:
                        rep["tests_healed"] += 1
                    self.activities.append(f"✅ {title[:24]}")
            elif itype == "test":
                rh = self._req(self.s, "GET", f"/api/v1/tests/{iid}/history")
                if _is_sq_test_perfect(_safe_json(rh)):
                    rep["tests_preserved_perfect"] += 1
                    self.activities.append(f"🛡️ {title[:24]}")
                elif not is_comp:
                    rs_t = self._req(self.s, "POST", f"/api/v1/tests/{iid}/start", {})
                    if rs_t is not None and rs_t.status_code == 200:
                        td = (_safe_json(rs_t) or {}).get("data") or {}
                        qmap = td.get("questions") or {}
                        omap = td.get("options") or {}
                        for tq in td.get("test_questions") or []:
                            qid_s = str(tq.get("question_id") or "")
                            qt = (qmap.get(qid_s) or {}).get("question_text", "")
                            opts = omap.get(qid_s) or []
                            ans_txt = self.bank.find_text_answer(qt)
                            chosen = self.bank.match_photo_en(qt, opts) if self.subject_id == self.spx_en_id else None
                            if chosen is None:
                                chosen = self.bank.match_option(opts, ans_txt)
                            if chosen is None and opts:
                                chosen = opts[0].get("id")
                            if chosen is not None:
                                self._req(self.s, "PUT", f"/api/v1/tests/{iid}/questions/{tq['id']}/answer", {"selected_option_id": chosen})
                        self._req(self.s, "POST", f"/api/v1/tests/{iid}/submit", {})
                        rep["tests_healed"] += 1
                    self.activities.append(f"✅ {title[:24]}")
                else:
                    rep["tests_preserved_perfect"] += 1
                    self.activities.append(f"🛡️ {title[:24]}")

            done += 1
            pct = int((done / max(1, total_items)) * 100)
            if self.progress_cb:
                self.progress_cb(title[:32], pct, f"{pct}%")

        if not rep["stopped"]:
            for gid, gkey in game_subjects:
                ok_g, preserved, note = self._run_sphinx_game(gid, gkey)
                if ok_g:
                    if preserved:
                        rep["sphinx_preserved"] += 1
                    else:
                        rep["sphinx_hydrated"] += 1
                self.activities.append(f"🎮 {note}")

        rep["ok"] = (not rep["stopped"]) and (rep["unverified_remaining"] == 0)
        rep["elapsed"] = round(time.time() - t0, 1)
        return rep


# ============================================================================
# 5. MAX `bot/bot.py` Entry Point (`_ui_sync_rt.run_ui_sync(_u_ctx)`)
# ============================================================================

def _edit_msg(bot: Any, text: str, cid: int, msg_id: int, reply_markup: Any) -> None:
    try:
        bot.edit_message_text(text, cid, msg_id, reply_markup=reply_markup, parse_mode="HTML")
    except Exception as exc:
        low = str(exc).lower()
        if "there is no text" in low or "no text" in low:
            try:
                bot.edit_message_caption(caption=text, chat_id=cid, message_id=msg_id, reply_markup=reply_markup, parse_mode="HTML")
            except Exception:
                pass
        elif "not modified" not in low:
            try:
                bot.edit_message_caption(caption=text, chat_id=cid, message_id=msg_id, reply_markup=reply_markup, parse_mode="HTML")
            except Exception:
                pass


def run_ui_sync(
    ctx: dict[str, Any],
    *,
    session_factory: Callable[[], requests.Session] = _new_session,
) -> dict[str, Any]:
    """Execute Zero-Gap UI Sync cleanly inside MAX bot worker thread."""
    bot = ctx["bot"]
    USERS = ctx["USERS"]
    DB = ctx["DB"]
    save_db = ctx["save_db"]
    card = ctx["card"]
    make_bar = ctx["make_bar"]
    fmt_dur = ctx["fmt_dur"]
    wait_if_paused = ctx["wait_if_paused"]
    control_markup = ctx["control_markup"]
    result_markup = ctx["result_markup"]
    back_markup = ctx["back_markup"]
    WRONG_LOGIN_TEXT = ctx["WRONG_LOGIN_TEXT"]
    OWNER_ID = ctx["OWNER_ID"]
    OWNER_USERNAME = ctx.get("OWNER_USERNAME", "")
    QUREO_BASE = str(ctx.get("QUREO_BASE") or "https://me-tp.qureo.education").rstrip("/")
    QUREO_PORTAL = str(ctx.get("QUREO_PORTAL") or "https://me-portal.qureo.education").rstrip("/")
    BASE = str(ctx.get("BASE") or "https://egy.app.spx-learning-square.com").rstrip("/")
    SUBJECT = int(ctx.get("SUBJECT") or 7)
    SPX_SUBJECT_EN = int(ctx.get("SPX_SUBJECT_EN") or 3)
    cid = ctx["cid"]
    msg_id = ctx["msg_id"]
    login_id = str(ctx.get("login_id") or "").strip()
    password = str(ctx.get("password") or "")
    platform = str(ctx.get("platform") or (USERS.get(cid, {}) or {}).get("platform") or "").strip().lower()

    platform_map = {
        "js": ("qureo", "javascript_ar", "JavaScript"),
        "python": ("qureo", "python_short_ar", "Python"),
        "js_en": ("qureo", "javascript_en", "JavaScript (لغات)"),
        "py_en": ("qureo", "python_short_en", "Python (لغات)"),
        "spx": ("spx", str(SUBJECT), "الثقافة المالية"),
        "spx_en": ("spx", str(SPX_SUBJECT_EN), "الثقافة المالية (لغات)"),
    }
    if platform not in platform_map:
        USERS.setdefault(cid, {})["running"] = False
        _edit_msg(bot, card("⚠️ لم يتم اختيار منصة", ["اختر المادة أولاً ثم أعد المحاولة."]), cid, msg_id, back_markup())
        return {"ok": False, "error": "UNKNOWN_PLATFORM"}

    kind, target_id, label = platform_map[platform]
    t0 = time.time()
    last_ui_ts = {"t": 0.0}

    def _stop_fn() -> bool:
        wait_if_paused(cid)
        st_u = USERS.get(cid, {})
        return bool(st_u.get("stopped")) or not bool(st_u.get("running", True))

    def _progress_cb(runner_acts: list[str], title: str, pct: int) -> None:
        now = time.time()
        if now - last_ui_ts["t"] < 1.8:
            return
        last_ui_ts["t"] = now
        txt = (
            card(
                f"🎨 جاري تعبئة الواجهة (Zero-Gap) — {label}",
                [
                    f"👤 كود: <code>{html.escape(login_id)}</code>",
                    f"📊 {make_bar(pct)} <b>{pct}%</b>",
                    f"🎯 {html.escape(str(title))}",
                    f"⏱ {fmt_dur(now - t0)}",
                ],
            )
            + "\n\n📝 <b>آخر النشاطات</b>\n"
            + "\n".join(f"  ◈ {x}" for x in runner_acts[-4:])
        )
        _edit_msg(bot, txt, cid, msg_id, control_markup(cid))

    _edit_msg(
        bot,
        card(f"🎨 جاري تسجيل الدخول وتعبئة الواجهة — {label}", [f"👤 كود: <code>{html.escape(login_id)}</code>"]),
        cid,
        msg_id,
        control_markup(cid),
    )

    if kind == "qureo":
        runner = _QureoZeroGapRunner(
            content_id=target_id,
            label=label,
            login_id=login_id,
            password=password,
            portal_base=QUREO_PORTAL,
            tp_base=QUREO_BASE,
            session_factory=session_factory,
            progress_cb=lambda title, pct, _extra: _progress_cb(runner.activities, title, pct),
            stop_fn=_stop_fn,
        )
        password = ""
        ok_login, err_login, bad_creds = runner.login()
        if not ok_login:
            USERS.setdefault(cid, {})["running"] = False
            if bad_creds:
                USERS[cid].pop("login_id", None)
                USERS[cid].pop("password", None)
                txt = WRONG_LOGIN_TEXT
            else:
                txt = f"❌ {html.escape(err_login)}"
            DB["failed"] = int(DB.get("failed") or 0) + 1
            save_db(DB)
            _edit_msg(bot, txt, cid, msg_id, back_markup())
            return {"ok": False, "error": "LOGIN_FAILED"}
        report = runner.run()
        acts = runner.activities
    else:
        runner_sq = _SpxAndSphinxRunner(
            subject_id=int(target_id),
            spx_en_id=SPX_SUBJECT_EN,
            login_id=login_id,
            password=password,
            base_url=BASE,
            session_factory=session_factory,
            progress_cb=lambda title, pct, _extra: _progress_cb(runner_sq.activities, title, pct),
            stop_fn=_stop_fn,
        )
        password = ""
        ok_login, bad_creds = runner_sq.login()
        if not ok_login:
            USERS.setdefault(cid, {})["running"] = False
            if bad_creds:
                USERS[cid].pop("login_id", None)
                USERS[cid].pop("password", None)
                txt = WRONG_LOGIN_TEXT
            else:
                txt = "❌ تعذر الاتصال بمنصة الثقافة المالية."
            DB["failed"] = int(DB.get("failed") or 0) + 1
            save_db(DB)
            _edit_msg(bot, txt, cid, msg_id, back_markup())
            return {"ok": False, "error": "LOGIN_FAILED"}
        report = runner_sq.run()
        acts = runner_sq.activities

    USERS.setdefault(cid, {})["running"] = False
    has_gaps = report.get("unverified_remaining", 0) > 0 or bool(report.get("unknown_talk_types"))
    stopped = bool(report.get("stopped"))
    meaningful_work = (
        report.get("verified_interactive", 0) > 0
        or report.get("tests_healed", 0) > 0
        or report.get("sphinx_hydrated", 0) > 0
        or report.get("sphinx_preserved", 0) > 0
    )

    if cid != OWNER_ID and meaningful_work and not stopped:
        cred = DB.get("credits", {}).get(str(cid))
        if isinstance(cred, int) and cred > 0:
            DB["credits"][str(cid)] = cred - 1

    if report.get("ok") and not has_gaps:
        DB["success"] = int(DB.get("success") or 0) + 1
        title_str = f"🎉 تم إكمال تعبئة الواجهة بنسبة 100% — {label}"
    elif stopped:
        title_str = f"⏹ تم إيقاف تعبئة الواجهة — {label}"
    else:
        DB["failed"] = int(DB.get("failed") or 0) + 1
        title_str = f"⚠️ اكتملت المراجعة مع نواقص في التوثيق — {label}"
    save_db(DB)

    summary_lines = [
        f"👤 كود: <code>{html.escape(login_id)}</code>",
        f"🧩 العناصر المتوقعة: <b>{report.get('expected_interactive', 0)}</b>   ✅ المؤكدة: <b>{report.get('verified_interactive', 0)}</b>",
        f"🆕 تمت تعبئته الآن: <b>{report.get('verified_on_reread', 0)}</b>   🛠️ شفاء ذاتي: <b>{report.get('self_healed', 0)}</b>",
        f"🛡️ محفوظ مسبقاً: <b>{report.get('already_hydrated', 0)}</b>   ❌ غير موثق: <b>{report.get('unverified_remaining', 0)}</b>",
        f"📝 اختبارات (محفوظة: <b>{report.get('tests_preserved_perfect', 0)}</b> · مُصلحة: <b>{report.get('tests_healed', 0)}</b>)",
    ]
    if report.get("sphinx_preserved") or report.get("sphinx_hydrated"):
        summary_lines.append(
            f"🎮 سفنكس: محفوظة <b>{report.get('sphinx_preserved', 0)}</b> · مكتملة <b>{report.get('sphinx_hydrated', 0)}</b>"
        )
    if report.get("unknown_talk_types"):
        summary_lines.append(f"⚠️ أنواع غير معروفة: <code>{html.escape(', '.join(report['unknown_talk_types']))}</code>")
    if report.get("error"):
        summary_lines.append(f"❌ <b>{html.escape(str(report['error']))}</b>")
    summary_lines.append(f"⏱ الوقت: <b>{fmt_dur(time.time() - t0)}</b>")

    final_text = (
        card(title_str, summary_lines)
        + f"\n\n📸 ابعت صورة النتيجة لـ {OWNER_USERNAME}\n\n📝 <b>ملخص النشاط</b>\n"
        + "\n".join(f"  ◈ {x}" for x in acts[-10:])
    )
    _edit_msg(bot, final_text, cid, msg_id, result_markup())

    if has_gaps:
        try:
            diag = {
                "platform": platform,
                "expected": report.get("expected_interactive"),
                "verified": report.get("verified_interactive"),
                "unverified_remaining": report.get("unverified_remaining"),
                "unknown_talk_types": report.get("unknown_talk_types"),
                "sample_unverified": (report.get("unverified_talks") or [])[:5],
            }
            bot.send_message(
                OWNER_ID,
                f"🔍 <b>تقرير تدقيق Zero-Gap — كود {html.escape(login_id)}</b>\n<code>{html.escape(json.dumps(diag, ensure_ascii=False)[:3200])}</code>",
                parse_mode="HTML",
            )
        except Exception:
            pass

    return report
