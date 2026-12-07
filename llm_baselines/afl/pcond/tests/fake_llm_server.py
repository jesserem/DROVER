"""A fake OpenAI-compatible chat server that answers AFL's agents in their formats, for testing the plumbing
without a GPU (pcond/tests/test_pipeline.sh).

It exercises the adaptation's edge cases: the description's constraint list contains a bracketed node list (the
parser must keep it whole), verdicts come with markdown and a preamble, and the generated program first lacks the
`best_solution` line, so the run fails AFL's output check and the repair loop must fix it.

  python fake_llm_server.py <port>
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SOLVER = r'''
import argparse, json, math, random

def read_vrp(path):
    ids, xy, dem, cap, kind, sec = [], {}, {}, None, "TSP", None
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == "TYPE":
            kind = t[-1]
        elif t[0] == "CAPACITY":
            cap = float(t[-1])
        elif t[0].endswith("_SECTION"):
            sec = t[0]
        elif t[0] in ("EOF", "-1"):
            sec = None
        elif sec == "NODE_COORD_SECTION":
            ids.append(int(t[0])); xy[int(t[0])] = (float(t[1]), float(t[2]))
        elif sec == "DEMAND_SECTION":
            dem[int(t[0])] = float(t[1])
    return {"kind": kind, "ids": ids, "xy": xy, "dem": dem, "cap": cap}

def d(a, b, inst):
    return math.dist(inst["xy"][a], inst["xy"][b])

def cost(routes, inst):
    return sum(d(r[i], r[i + 1], inst) for r in routes for i in range(len(r) - 1))

def initial(inst):
    if inst["kind"] == "TSP":
        left, tour = set(inst["ids"][1:]), [inst["ids"][0]]
        while left:
            nxt = min(left, key=lambda v: d(tour[-1], v, inst)); tour.append(nxt); left.remove(nxt)
        return [tour + [tour[0]]]
    left, routes = set(inst["ids"]) - {0}, []
    while left:
        r, load = [0], 0.0
        while True:
            ok = [v for v in left if load + inst["dem"][v] <= inst["cap"]]
            if not ok:
                break
            nxt = min(ok, key=lambda v: d(r[-1], v, inst)); r.append(nxt); load += inst["dem"][nxt]; left.remove(nxt)
        routes.append(r + [0])
    return routes

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--path"); p.add_argument("--iteration", type=int, default=100)
    a = p.parse_args()
    inst = read_vrp(a.path)
    best = initial(inst)
    c = cost(best, inst)
    print(f"the initial process is successful, the initial cost is {c}")
    for _ in range(a.iteration):
        random.random()
    print(f"the process is successful, the best cost is {c}")
    PRINT_SOLUTION
'''

CODE_FIRST = SOLVER.replace("PRINT_SOLUTION", "pass")
CODE_FIXED = SOLVER.replace("PRINT_SOLUTION", 'print("best_solution: " + json.dumps(best))')


def answer(prompt: str) -> str:
    if "1) [problem description]" in prompt:
        sent = re.search(r"PREFERENCE : (.*)", prompt)
        sent = sent.group(1) if sent else "none"
        return ("Here is my analysis.\n1) [A routing problem over the listed nodes.]\n"
                f"2) [1) Visit constraint (V): every node once. 2) Preference (P): {sent} [as stated]]\n"
                '3) **"PCOND-VRP"**')
    if "4) []" in prompt:
        return "4) [node_coordinates, demands, capacity, preference_nodes]\n5) [best feasible routes]\n6) [minimize distance]"
    if "right2" in prompt:
        return "**right1:** True\n**jud1:** consistent\n**right2:** True\n**jud2:** consistent"
    if "right1" in prompt and "Output format must be exactly 2 lines" in prompt:
        return "Sure.\nright1: True\njud1: the code is fine"
    if "Analyse the error message" in prompt:
        return "jud1: the program does not print best_solution; add the print."
    if "issues: " in prompt and "revised suggestions" in prompt:   # revise after a failed run
        return "```python\n" + CODE_FIXED + "\n```"
    if "Generate a Python function" in prompt or "Please correct the code" in prompt:
        return "```python\n" + CODE_FIRST + "\n```"
    return "right1: True\njud1: ok"


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = answer(body["messages"][0]["content"])
        out = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": len(body["messages"][0]["content"]) // 4, "completion_tokens": len(text) // 4}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print("fake LLM server on", sys.argv[1], flush=True)
    threading.Event().wait()
