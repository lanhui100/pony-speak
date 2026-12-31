#!/usr/bin/env python3
"""Endpoint probe for polish and gemini-decision-2 SystemOne endpoints.

Reads credentials strictly from /tmp/pony-eval/.env at runtime.
Supports --decision-only to probe POST /v1/systemone until HTTP 200 OK.
"""

import argparse
import http.client
import json
import ssl
import sys
import time
import urllib.parse
from pathlib import Path

ENV_PATH = Path("/tmp/pony-eval/.env")
USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
TIMEOUT_SEC = 30


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def make_conn(url: str) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(
            parsed.hostname or "",
            parsed.port or 443,
            timeout=TIMEOUT_SEC,
            context=ssl.create_default_context(),
        )
    else:
        conn = http.client.HTTPConnection(
            parsed.hostname or "", parsed.port or 80, timeout=TIMEOUT_SEC
        )
    return conn, path


def post_json(conn: http.client.HTTPConnection, path: str, api_key: str, payload: dict) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "User-Agent": USER_AGENT,
        "Connection": "keep-alive",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Authorization": f"Bearer {api_key}",
    }
    t0 = time.perf_counter()
    conn.request("POST", path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw[:500]
    return {"status": resp.status, "total_ms": ms, "body": parsed}


def probe_reasoning_flags(env: dict[str, str]) -> list[dict]:
    url = env["POLISH_BASE_URL"].rstrip("/") + "/chat/completions"
    model = env["POLISH_MODEL"]
    api_key = env["POLISH_API_KEY"]
    msgs = [
        {"role": "system", "content": "你是语音输入润色引擎。只输出润色后的最终文本，不加说明。"},
        {"role": "user", "content": "<transcript>\n那个我们今天把 Tauri 的 clippy warning 给修一下然后 squash merge\n</transcript>"},
    ]
    variants = [
        ("reasoning_effort_none", {"reasoning_effort": "none"}),
        ("reasoning_effort_minimal", {"reasoning_effort": "minimal"}),
        ("reasoning_obj_none_exclude", {"reasoning": {"effort": "none", "exclude": True}}),
    ]
    conn, path = make_conn(url)
    out = []
    for label, extra in variants:
        payload = {"model": model, "messages": msgs, "temperature": 0.0, **extra}
        res = post_json(conn, path, api_key, payload)
        b = res["body"] if isinstance(res["body"], dict) else {}
        usage = b.get("usage") or {}
        choices = b.get("choices") or []
        msg = choices[0].get("message") if choices else {}
        out.append(
            {
                "label": label,
                "status": res["status"],
                "total_ms": res["total_ms"],
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "has_reasoning_content": bool((msg or {}).get("reasoning_content")),
                "content": (msg or {}).get("content"),
                "error": b.get("error"),
            }
        )
    conn.close()
    return out


def probe_systemone_200(env: dict[str, str]) -> list[dict]:
    url = env["DECISION_URL"]
    model = env["DECISION_MODEL"]
    api_key = env["DECISION_API_KEY"]
    state = "active_app=Cursor; selected_text='你好世界'; transcript='把这段翻译成英文'"

    variants = [
        (
            "v1_type_noul_and_choice_options",
            {
                "model": model,
                "state": state,
                "questions": {
                    "needs_visual": {
                        "instructions": "Does this transcript require inspecting the screen or screenshot to disambiguate references?",
                        "type": "noul",
                    },
                    "intent": {
                        "instructions": "Classify whether transcript is dictation or an explicit edit_selection command on selected_text.",
                        "type": "choice",
                        "options": ["dictation", "edit_selection"],
                    },
                },
            },
        ),
        (
            "v2_type_noul_and_choice_criteria",
            {
                "model": model,
                "state": state,
                "questions": {
                    "needs_visual": {
                        "instructions": "Does this transcript require inspecting the screen to disambiguate references?",
                        "type": "noul",
                    },
                    "intent": {
                        "instructions": "Classify the user intent.",
                        "type": "choice",
                        "choices": ["dictation", "edit_selection"],
                    },
                },
            },
        ),
        (
            "v3_instructions_only",
            {
                "model": model,
                "state": state,
                "questions": {
                    "needs_visual": {
                        "instructions": "Does this transcript require inspecting the screen? Answer true or false.",
                    },
                    "intent": {
                        "instructions": "Classify intent as dictation or edit_selection.",
                    },
                },
            },
        ),
        (
            "v4_type_boolean_and_choice_values",
            {
                "model": model,
                "state": state,
                "questions": {
                    "needs_visual": {
                        "instructions": "Does this transcript require inspecting the screen?",
                        "type": "boolean",
                    },
                    "intent": {
                        "instructions": "Classify intent as dictation or edit_selection.",
                        "type": "enum",
                        "values": ["dictation", "edit_selection"],
                    },
                },
            },
        ),
        (
            "v5_choice_options_dict",
            {
                "model": model,
                "state": state,
                "questions": {
                    "needs_visual": {
                        "instructions": "Does this transcript require inspecting the screen?",
                        "type": "noul",
                    },
                    "intent": {
                        "instructions": "Classify the user intent.",
                        "type": "choice",
                        "options": {
                            "dictation": "Normal voice dictation",
                            "edit_selection": "Explicit command to edit selected_text",
                        },
                    },
                },
            },
        ),
        (
            "v6_state_object_noul_choice",
            {
                "model": model,
                "state": {
                    "active_app": "Cursor",
                    "selected_text": "你好世界",
                    "transcript": "把这段翻译成英文",
                },
                "questions": {
                    "needs_visual": {
                        "instructions": "Does this transcript require inspecting the screen?",
                        "type": "noul",
                    },
                    "intent": {
                        "instructions": "Classify intent.",
                        "type": "choice",
                        "criteria": {
                            "dictation": "Normal dictation",
                            "edit_selection": "Edit selected text",
                        },
                    },
                },
            },
        ),
    ]

    conn, path = make_conn(url)
    out = []
    for label, payload in variants:
        res = post_json(conn, path, api_key, payload)
        entry = {
            "label": label,
            "status": res["status"],
            "total_ms": res["total_ms"],
            "request": payload,
            "response": res["body"],
        }
        out.append(entry)
        if res["status"] == 200:
            res_warm = post_json(conn, path, api_key, payload)
            out.append(
                {
                    "label": f"{label}_warm",
                    "status": res_warm["status"],
                    "total_ms": res_warm["total_ms"],
                    "response": res_warm["body"],
                }
            )
            break
    conn.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decision-only", action="store_true")
    args = parser.parse_args()

    env = load_env(ENV_PATH)
    result: dict = {"systemone_probes": probe_systemone_200(env)}
    if not args.decision_only:
        result["reasoning_probes"] = probe_reasoning_flags(env)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
