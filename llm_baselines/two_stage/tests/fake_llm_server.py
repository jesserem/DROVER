"""A fake OpenAI-compatible chat server for testing generate.py without a GPU (tests/test_pipeline.sh).

- Round 0 (no assistant turn yet): the base program from the prompt, broken so that it prints no SOLUTION line, after
  a reasoning part. Its validation run fails, so generate.py must send the error back.
- A repair round (the conversation has an assistant turn): the base program unchanged, so validation passes.
- A request whose seed is divisible by 5 gets a reply without code, so generate.py must sample the round again.

  python fake_llm_server.py <port>
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_CODE = re.compile(r"```python\n(.*?)```", re.S)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        base = _CODE.findall(msgs[1]["content"])[-1]
        if body["seed"] % 5 == 0:
            content = "I would add the constraint to the model."
        elif any(m["role"] == "assistant" for m in msgs):
            assert "failed: the program printed no `SOLUTION:` line." in msgs[-1]["content"], msgs[-1]["content"]
            content = f"Fixed: the output line is spelled correctly now.\n\n```python\n{base}```\n"
        else:
            content = f"Here is the program.\n\n```python\n{base.replace('SOLUTION:', 'SOLUTON:')}```\n"
        reply = {"choices": [{"message": {"role": "assistant", "content": content,
                                          "reasoning_content": "The requirement names some nodes."},
                              "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": len(json.dumps(msgs)) // 4, "completion_tokens": len(content) // 4}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
