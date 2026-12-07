"""Stand-in for AFL's OpenAI client, backed by a local OpenAI-compatible server (vLLM serving Gemma-4-26B-A4B-it, see README).

AFL's agents call `client.responses.create(model=..., input=prompt).output_text`. This module keeps that interface
and sends each call as one chat completion to $AFL_LLM_BASE_URL. AFL's model names (gpt-4.1, gpt-4o-mini) are
ignored: every agent uses the served model. Thinking is off (GPT-4.1 does not reason). Each call is appended to
$AFL_LLM_LOG as one JSON line, and prompt plus reply to $AFL_LLM_TRANSCRIPT if that is set.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import types
import urllib.error
import urllib.request

BASE_URL = os.environ.get("AFL_LLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL = os.environ.get("AFL_LLM_MODEL", "gemma-4-31b-it")
MAX_TOKENS = int(os.environ.get("AFL_LLM_MAX_TOKENS", "12288"))
# Gemma-4's recommended sampling (generation_config.json); GPT-4.1's API default is also temperature 1.
TEMPERATURE = float(os.environ.get("AFL_LLM_TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("AFL_LLM_TOP_P", "0.95"))
TOP_K = int(os.environ.get("AFL_LLM_TOP_K", "64"))
SEED = int(os.environ.get("AFL_LLM_SEED", "0"))
TIMEOUT = float(os.environ.get("AFL_LLM_TIMEOUT", "1800"))
RETRIES = int(os.environ.get("AFL_LLM_RETRIES", "5"))
LOG = os.environ.get("AFL_LLM_LOG")
TRANSCRIPT = os.environ.get("AFL_LLM_TRANSCRIPT")

# Gemma-4 writes its reasoning between <|channel>thought and <channel|>; the 31B emits an empty block even with
# thinking off. vLLM's gemma4 reasoning parser removes it; this is the fallback when the server runs without it.
_THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)

_calls = 0


class LLMError(RuntimeError):
    pass


def _post(body: dict) -> dict:
    req = urllib.request.Request(f"{BASE_URL}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read())


def _append(path: str | None, rec: dict) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ask(prompt: str, tag: str = "") -> str:
    global _calls
    _calls += 1
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K, "seed": SEED * 100_003 + _calls,
            "chat_template_kwargs": {"enable_thinking": False}}
    t0, err = time.time(), None
    for attempt in range(RETRIES):
        try:
            resp = _post(body)
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:500]
            err = f"HTTP {e.code}: {msg}"
            # A prompt near the context limit leaves less than max_tokens: let the server use what is left.
            if e.code == 400 and "max_tokens" in body and ("context" in msg or "max_tokens" in msg):
                body.pop("max_tokens")
                continue
            if e.code < 500:
                raise LLMError(err)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 5 * 2 ** attempt))
    else:
        raise LLMError(f"no reply after {RETRIES} attempts: {err}")
    choice = resp["choices"][0]
    msg = choice["message"]
    text = _THOUGHT.sub("", msg.get("content") or "").strip()
    # With thinking off there is no reasoning, so text that a reasoning parser filed as reasoning is the answer.
    from_reasoning = not text and bool(msg.get("reasoning_content") or msg.get("reasoning"))
    if from_reasoning:
        text = _THOUGHT.sub("", msg.get("reasoning_content") or msg.get("reasoning")).strip()
    usage = resp.get("usage") or {}
    rec = {"call": _calls, "tag": tag, "prompt_tokens": usage.get("prompt_tokens"),
           "completion_tokens": usage.get("completion_tokens"), "seconds": round(time.time() - t0, 2),
           "finish_reason": choice.get("finish_reason"), "from_reasoning": from_reasoning}
    _append(LOG, rec)
    _append(TRANSCRIPT, {**rec, "prompt": prompt, "reply": text})
    return text


class _Responses:
    @staticmethod
    def create(model: str = "", input: str = "", **_):
        # tag = AFL's own model name plus the agent function that called, e.g. "gpt-4.1:code_jud<code_gen"
        f1, f2 = sys._getframe(1), sys._getframe(2)
        tag = f"{model}:{f1.f_code.co_name}<{f2.f_code.co_name}"
        return types.SimpleNamespace(output_text=ask(input, tag))


client = types.SimpleNamespace(responses=_Responses())
