"""Test helper: give every prepared instance a "program" that prints its label solution, as if the LLM wrote it.

Run through execute.py and score.py, every instance must then succeed with gap 0: this checks the id mapping from
the PCond line to instance.json, the output parser and validator, and the scorer, without an LLM (test_labels.sh).

  python -P -m llm_baselines.two_stage.tests.label_programs <run dir>
"""
import json
import os
import sys

TEMPLATE = '''import json, time
start = time.perf_counter()
print("SOLUTION:", json.dumps({solution}))
print("SOLVE_SECONDS:", round(time.perf_counter() - start, 4))
'''


def label_solution(meta: dict):
    ids = meta["ids"]
    if meta["problem"] == "tsp":
        tour = [v - 1 for v in meta["label_route"]]
        if len(tour) > 1 and tour[0] == tour[-1]:
            tour = tour[:-1]
        return [ids[k] for k in tour]
    if meta["problem"] == "cvrp":
        routes, cur = [], []
        for v in meta["label_route"] + [0]:
            if v == 0:
                if cur:
                    routes.append(cur)
                cur = []
            elif v > 0:
                cur.append(ids[v - 1])
        return routes
    return [ids[k] for k in meta["label_selected"]]


def main(out: str):
    for ln in open(os.path.join(out, "instances.jsonl")):
        uid = json.loads(ln)["uid"]
        meta = json.load(open(os.path.join(out, "meta", f"{uid}.json")))
        work = os.path.join(out, "work", uid)
        os.makedirs(os.path.join(work, "r0"), exist_ok=True)
        with open(os.path.join(work, "r0", "program.py"), "w") as fh:
            fh.write(TEMPLATE.format(solution=json.dumps(label_solution(meta))))
        with open(os.path.join(work, "gen.json"), "w") as fh:
            json.dump({"uid": uid, "status": "ok", "final_round": 0, "first_round": 0, "rounds": []}, fh)


if __name__ == "__main__":
    main(sys.argv[1])
