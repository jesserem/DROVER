"""Chat client for the local vLLM server that serves Gemma-4-26B-A4B-it (slurm/generate.slurm starts it).

One call is one chat completion with Gemma-4's recommended sampling (temperature 1.0, top-p 0.95, top-k 64, from
its generation_config.json), a seed per instance and round, and thinking on: the server's gemma4 reasoning parser
returns the thought apart from the answer. Server errors are retried with backoff; a prompt too close to the
context limit is retried without max_tokens, so the server uses what is left (as AFL's llm_backend.py does).
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

# Gemma-4 writes its reasoning between <|channel>thought and <channel|>; without the reasoning parser it would
# stay in the content.
_THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)


class LLMError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str, model: str, max_tokens: int = 30000, thinking: bool = True,
                 temperature: float = 1.0, top_p: float = 0.95, top_k: int = 64, timeout: float = 3600,
                 retries: int = 5):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens, self.thinking = model, max_tokens, thinking
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        self.timeout, self.retries = timeout, retries

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def chat(self, messages: list[dict], seed: int) -> dict:
        """{"content", "reasoning", "finish_reason", "prompt_tokens", "completion_tokens", "seconds"}."""
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, "seed": seed,
                **self.sampling, "chat_template_kwargs": {"enable_thinking": self.thinking}}
        t0, err = time.time(), None
        for attempt in range(self.retries):
            try:
                resp = self._post(body)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:500]
                err = f"HTTP {e.code}: {msg}"
                if e.code == 400 and "max_tokens" in body and ("context" in msg or "max_tokens" in msg):
                    body.pop("max_tokens")
                    continue
                if e.code < 500:
                    raise LLMError(err)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 5 * 2 ** attempt))
        else:
            raise LLMError(f"no reply after {self.retries} attempts: {err}")
        choice = resp["choices"][0]
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        inline = _THOUGHT.findall(content)
        if inline:
            reasoning, content = reasoning + "".join(inline), _THOUGHT.sub("", content)
        usage = resp.get("usage") or {}
        return {"content": content.strip(), "reasoning": reasoning.strip(), "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "seconds": round(time.time() - t0, 2)}
