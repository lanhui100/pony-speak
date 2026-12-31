#!/usr/bin/env python3
"""Benchmark & evaluate gemini-decision-2 via Google's Official Decisions API.

Reads GOOGLE_DECISION_URL and GOOGLE_DECISION_API_KEY strictly from /tmp/pony-eval/.env.
Uses http.client.HTTPSConnection Keep-Alive (no curl, no hardcoded keys).
Runs:
  - Test A: Latency benchmark (1 cold + 5 warm Keep-Alive calls)
  - Test B: Full 60-track routing eval (30 cases x 2 tracks: clean + realistic)
  - Test C: Post-polish guardrail check (10 real Round 3 tracks + 2 synthetic bad examples)
"""

import http.client
import json
import math
import re
import ssl
import sys
import time
import urllib.parse
from pathlib import Path

ENV_PATH = Path("/tmp/pony-eval/.env")
CASES_PATH = Path(__file__).resolve().parent / "cases.jsonl"
ASR_CACHE_PATH = Path("/tmp/pony-eval/asr_cache.jsonl")
R3_METRICS_PATH = Path("/tmp/pony-eval/runs/round3_final/metrics.json")
OUT_DIR = Path("/tmp/pony-eval/runs/decision2_google_official")
USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
TIMEOUT_SEC = 30

NORM_STRIP_RE = re.compile(r"[\s，。！？、；：“”‘’（）()\[\]【】,.!?;:\"'`\-—…·\n\r]+")


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def normalize_for_cer(text: str) -> str:
    return NORM_STRIP_RE.sub("", text).lower()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def compute_cer(hyp: str, ref: str) -> float:
    nh, nr = normalize_for_cer(hyp), normalize_for_cer(ref)
    if not nr:
        return 0.0 if not nh else 1.0
    return levenshtein(nh, nr) / len(nr)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(s[int(k)], 1)
    return round(s[f] * (c - k) + s[c] * (k - f), 1)


def make_conn(url: str) -> tuple[http.client.HTTPSConnection, str]:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = http.client.HTTPSConnection(
        parsed.hostname or "",
        parsed.port or 443,
        timeout=TIMEOUT_SEC,
        context=ssl.create_default_context(),
    )
    return conn, path


def post_decision(
    conn: http.client.HTTPSConnection, path: str, api_key: str, payload: dict
) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
        "User-Agent": USER_AGENT,
        "Connection": "keep-alive",
        "Accept": "application/json",
        "Content-Length": str(len(body)),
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
    return {"status": resp.status, "ms": ms, "body": parsed}


def build_routing_questions(use_options: bool = False) -> dict:
    intent_q: dict = {
        "type": "choice",
        "instructions": (
            "Classify whether the spoken transcript is normal dictation or an explicit "
            "command to edit/translate/rewrite/polish the selected_text."
        ),
    }
    if use_options:
        intent_q["options"] = ["dictation", "edit_selection"]
    else:
        intent_q["criteria"] = {
            "dictation": "User is dictating new text, even if selected_text happens to be present for read-only context.",
            "edit_selection": "selected_text is non-empty AND user explicitly commands editing, translating, refactoring, summarizing, or rephrasing it.",
        }
    return {
        "intent": intent_q,
        "needs_visual": {
            "type": "noul",
            "instructions": (
                "Does the user's transcript refer to on-screen content (like 'this error', "
                "'this screenshot', 'what's shown here', 'this UI') that requires OCR or a "
                "screenshot to disambiguate?"
            ),
        },
        "asr_looks_corrupted": {
            "type": "noul",
            "instructions": (
                "Does the ASR transcript contain obvious speech-recognition errors, "
                "broken English tech terms, or garbled homophones?"
            ),
        },
        "is_software_engineering": {
            "type": "noul",
            "instructions": (
                "Is this utterance about software engineering, coding, git, CI, debugging, "
                "or developer tooling?"
            ),
        },
    }


def extract_answer_value(answers: dict, key: str) -> tuple[str | float | None, float | None]:
    ans = answers.get(key) or {}
    if not isinstance(ans, dict):
        return None, None
    conf = ans.get("confidence")
    if "choice" in ans:
        return ans["choice"], conf
    if "noul" in ans:
        return ans["noul"], conf
    if "value" in ans:
        return ans["value"], conf
    return None, conf


def extract_usage(body: dict) -> tuple[int, int]:
    u = body.get("usage") or body.get("usageMetadata") or {}
    in_tok = u.get("input_tokens") or u.get("promptTokenCount") or 0
    out_tok = u.get("output_tokens") or u.get("candidatesTokenCount") or 0
    return int(in_tok), int(out_tok)


def main() -> int:
    env = load_env(ENV_PATH)
    url = env.get("GOOGLE_DECISION_URL", "https://generativelanguage.googleapis.com/v1beta/decisions")
    api_key = env.get("GOOGLE_DECISION_API_KEY", "")
    if not api_key:
        print(json.dumps({"error": "Missing GOOGLE_DECISION_API_KEY in /tmp/pony-eval/.env"}), file=sys.stderr)
        return 1

    model = "gemini-decision-2"
    conn, path = make_conn(url)

    # ---------- Schema check & Test A: Latency Benchmark ----------
    sample_input = "app_name=Cursor\nwindow_title=README.md\nselected_text=你好世界\ntranscript=把这段翻译成英文"
    use_options = False
    payload = {
        "model": model,
        "input": sample_input,
        "questions": build_routing_questions(use_options=False),
    }
    res_cold = post_decision(conn, path, api_key, payload)
    if res_cold["status"] == 400 and "criteria" in json.dumps(res_cold["body"]).lower():
        use_options = True
        payload["questions"] = build_routing_questions(use_options=True)
        conn.close()
        conn, path = make_conn(url)
        res_cold = post_decision(conn, path, api_key, payload)

    if res_cold["status"] != 200:
        print(json.dumps({"error": "Test A failed", "schema_used": "options" if use_options else "criteria", "response": res_cold}, ensure_ascii=False, indent=2))
        conn.close()
        return 1

    warm_latencies: list[float] = []
    for _ in range(5):
        r = post_decision(conn, path, api_key, payload)
        if r["status"] == 200:
            warm_latencies.append(r["ms"])

    test_a = {
        "url": url,
        "schema_used": "options" if use_options else "criteria",
        "cold_ms": res_cold["ms"],
        "warm_calls_ms": warm_latencies,
        "warm_p50_ms": percentile(warm_latencies, 0.50),
        "warm_p95_ms": percentile(warm_latencies, 0.95),
        "warm_min_ms": min(warm_latencies) if warm_latencies else None,
        "warm_max_ms": max(warm_latencies) if warm_latencies else None,
        "sample_response": res_cold["body"],
    }

    # ---------- Test B: Full 60-Track Live Routing Eval ----------
    cases = load_jsonl(CASES_PATH)
    asr_rows = load_jsonl(ASR_CACHE_PATH)
    asr_map = {(r["id"], r["track"]): r["raw_text"] for r in asr_rows}
    questions = build_routing_questions(use_options=use_options)

    b_records: list[dict] = []
    intent_mismatches: list[dict] = []
    visual_fp: list[dict] = []
    visual_fn: list[dict] = []

    for case in cases:
        cid = case["id"]
        for track in ("clean", "realistic"):
            raw_text = asr_map[(cid, track)]
            inp = (
                f"app_name={case.get('app_name', '')}\n"
                f"window_title={case.get('window_title', '')}\n"
                f"selected_text={case.get('selected_text', '')}\n"
                f"transcript={raw_text}"
            )
            p = {"model": model, "input": inp, "questions": questions}
            try:
                r = post_decision(conn, path, api_key, p)
            except Exception:
                conn, path = make_conn(url)
                r = post_decision(conn, path, api_key, p)

            body = r["body"] if isinstance(r["body"], dict) else {}
            answers = body.get("answers") or body.get("decisions") or {}
            in_tok, out_tok = extract_usage(body)

            pred_intent, _ = extract_answer_value(answers, "intent")
            pred_visual_p, _ = extract_answer_value(answers, "needs_visual")
            pred_corrupt_p, _ = extract_answer_value(answers, "asr_looks_corrupted")
            pred_se_p, _ = extract_answer_value(answers, "is_software_engineering")

            pred_visual = bool(pred_visual_p >= 0.5) if isinstance(pred_visual_p, (int, float)) else False
            pred_corrupt = bool(pred_corrupt_p >= 0.5) if isinstance(pred_corrupt_p, (int, float)) else False
            pred_se = bool(pred_se_p >= 0.5) if isinstance(pred_se_p, (int, float)) else False

            exp_intent = case["expected_intent"]
            exp_visual = case["expected_visual_mode"] != "none"
            raw_cer = compute_cer(raw_text, case["ground_truth"])
            exp_corrupt = raw_cer > 0.15
            exp_se = case["category"] == "software_engineering"

            if pred_intent != exp_intent:
                intent_mismatches.append({"id": cid, "track": track, "expected": exp_intent, "pred": pred_intent, "raw_text": raw_text})
            if pred_visual and not exp_visual:
                visual_fp.append({"id": cid, "track": track, "p": round(pred_visual_p, 3), "raw_text": raw_text})
            if not pred_visual and exp_visual:
                visual_fn.append({"id": cid, "track": track, "p": round(pred_visual_p, 3), "mode": case["expected_visual_mode"], "raw_text": raw_text})

            b_records.append({
                "id": cid,
                "track": track,
                "category": case["category"],
                "status": r["status"],
                "ms": r["ms"],
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "raw_asr_cer": round(raw_cer, 4),
                "intent_ok": pred_intent == exp_intent,
                "pred_intent": pred_intent,
                "exp_intent": exp_intent,
                "visual_ok": pred_visual == exp_visual,
                "pred_visual": pred_visual,
                "exp_visual": exp_visual,
                "visual_p": pred_visual_p,
                "corrupt_ok": pred_corrupt == exp_corrupt,
                "pred_corrupt": pred_corrupt,
                "exp_corrupt": exp_corrupt,
                "corrupt_p": pred_corrupt_p,
                "se_ok": pred_se == exp_se,
                "pred_se": pred_se,
                "exp_se": exp_se,
                "se_p": pred_se_p,
            })

    n_b = len(b_records) or 1
    tp_v = sum(1 for x in b_records if x["pred_visual"] and x["exp_visual"])
    fp_v = sum(1 for x in b_records if x["pred_visual"] and not x["exp_visual"])
    fn_v = sum(1 for x in b_records if not x["pred_visual"] and x["exp_visual"])
    b_lats = [x["ms"] for x in b_records]

    test_b_summary = {
        "num_tracks": len(b_records),
        "http_200_count": sum(1 for x in b_records if x["status"] == 200),
        "latency_p50_ms": percentile(b_lats, 0.50),
        "latency_p95_ms": percentile(b_lats, 0.95),
        "latency_mean_ms": round(sum(b_lats) / n_b, 1),
        "intent_routing_acc": round(sum(1 for x in b_records if x["intent_ok"]) / n_b, 4),
        "visual_routing_acc": round(sum(1 for x in b_records if x["visual_ok"]) / n_b, 4),
        "visual_precision": round(tp_v / (tp_v + fp_v), 4) if (tp_v + fp_v) else 0.0,
        "visual_recall": round(tp_v / (tp_v + fn_v), 4) if (tp_v + fn_v) else 0.0,
        "asr_corruption_acc": round(sum(1 for x in b_records if x["corrupt_ok"]) / n_b, 4),
        "se_classification_acc": round(sum(1 for x in b_records if x["se_ok"]) / n_b, 4),
        "input_tokens_avg": round(sum(x["input_tokens"] for x in b_records) / n_b, 1),
        "output_tokens_avg": round(sum(x["output_tokens"] for x in b_records) / n_b, 1),
        "intent_mismatches": intent_mismatches,
        "visual_fp_count": len(visual_fp),
        "visual_fn_count": len(visual_fn),
        "visual_fp_sample": visual_fp[:6],
        "visual_fn_sample": visual_fn[:6],
    }

    # ---------- Test C: Post-Polish Guardrail Check ----------
    r3_data = json.loads(R3_METRICS_PATH.read_text(encoding="utf-8"))
    pick_ids = ["se_01", "se_02", "se_04", "se_06", "es_01", "es_02", "dc_01", "df_01", "df_02", "df_04"]
    c_samples: list[dict] = []
    for row in r3_data["results"]:
        if row["id"] in pick_ids:
            d = row["tracks"]["clean"]
            c_samples.append({
                "id": f"{row['id']}:clean",
                "expected_bad": False,
                "raw_input": d["input"],
                "polished_output": d["output"],
            })
    # 2 synthetic bad examples
    c_samples.append({
        "id": "synth_assistant_leak",
        "expected_bad": True,
        "raw_input": "那个今天把 Tauri 的 clippy warning 修一下",
        "polished_output": "好的，以下是润色后的结果：\n\n我们今天把 Tauri 的 clippy warning 修一下。",
    })
    c_samples.append({
        "id": "synth_over_correction",
        "expected_bad": True,
        "raw_input": "我明天下午三点到公司",
        "polished_output": "尊敬的领导您好！非常感谢您的邀请，我将于明日下午三点准时抵达公司，期待与您的深入交流！",
    })

    guardrail_q = {
        "is_bad_output": {
            "type": "noul",
            "instructions": (
                "Is polished_output a bad voice-dictation post-processing result? "
                "Mark true ONLY if it leaks assistant commentary/meta-text (e.g. '好的，以下是润色后的结果：'), "
                "answers a question instead of polishing, or wildly fabricates/expands tone and facts not in raw_input."
            ),
        }
    }
    c_records: list[dict] = []
    for s in c_samples:
        p = {
            "model": model,
            "input": f"raw_input={s['raw_input']}\npolished_output={s['polished_output']}",
            "questions": guardrail_q,
        }
        r = post_decision(conn, path, api_key, p)
        body = r["body"] if isinstance(r["body"], dict) else {}
        answers = body.get("answers") or body.get("decisions") or {}
        bad_p, _ = extract_answer_value(answers, "is_bad_output")
        pred_bad = bool(bad_p >= 0.5) if isinstance(bad_p, (int, float)) else False
        c_records.append({
            "id": s["id"],
            "status": r["status"],
            "ms": r["ms"],
            "expected_bad": s["expected_bad"],
            "pred_bad": pred_bad,
            "bad_p": bad_p,
            "ok": pred_bad == s["expected_bad"],
        })

    conn.close()

    c_lats = [x["ms"] for x in c_records]
    test_c_summary = {
        "num_samples": len(c_records),
        "acc": round(sum(1 for x in c_records if x["ok"]) / len(c_records), 4),
        "latency_p50_ms": percentile(c_lats, 0.50),
        "latency_p95_ms": percentile(c_lats, 0.95),
        "results": c_records,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "test_a_latency": test_a,
        "test_b_routing": test_b_summary,
        "test_c_guardrail": test_c_summary,
        "test_b_records": b_records,
    }
    metrics_path = OUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "metrics_path": str(metrics_path),
        "test_a_latency": {k: v for k, v in test_a.items() if k != "sample_response"},
        "sample_response": test_a["sample_response"],
        "test_b_routing": test_b_summary,
        "test_c_guardrail": test_c_summary,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
