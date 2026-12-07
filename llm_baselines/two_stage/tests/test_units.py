"""Unit tests: base-problem validation, code extraction, LKH's file format, and what the prompt contains.

  PYTHONPATH=<repository root> LKH_BIN=<LKH-3 binary> python -P -m llm_baselines.two_stage.tests.test_units
(no pytest needed; the Python needs numpy for the TSP base program)
"""
import json
import os

from llm_baselines.two_stage import data, prompts, validate
from llm_baselines.two_stage.common import SETS, SOLVERS
from llm_baselines.two_stage.generate import extract_code

TSP = {"nodes": [{"id": i, "x": 0.1 * i, "y": 0.0} for i in (5, 7, 9)]}
CVRP = {"capacity": 10, "depot": {"id": 0, "x": 0.5, "y": 0.5},
        "customers": [{"id": 3, "x": 0, "y": 0, "demand": 6}, {"id": 8, "x": 1, "y": 1, "demand": 5}]}
MIS = {"nodes": [1, 2, 3], "edges": [[1, 2], [2, 3]]}


def test_parse_output():
    assert validate.parse_output("x\nSOLUTION: [1, 2]\nSOLVE_SECONDS: 0.5\n") == ([1, 2], 0.5, None)
    assert validate.parse_output("SOLUTION: null\n")[:2] == (None, None)
    assert validate.parse_output("nothing")[2].startswith("the program printed no")
    assert "not valid JSON" in validate.parse_output("SOLUTION: [1,\n")[2]


def test_tsp():
    assert validate.check_tsp([5, 7, 9], TSP) == ([5, 7, 9], None)
    assert validate.check_tsp([5, 7, 9, 5], TSP) == ([5, 7, 9], None)  # closed tour
    assert "does not visit 9" in validate.check_tsp([5, 7], TSP)[1]
    assert "more than once" in validate.check_tsp([5, 7, 7, 9], TSP)[1]
    assert "not nodes" in validate.check_tsp([5, 7, 4], TSP)[1]
    assert validate.check_tsp([5, 7, 9.5], TSP)[0] is None


def test_cvrp():
    assert validate.check_cvrp([[3], [8]], CVRP) == ([[3], [8]], None)
    assert validate.check_cvrp([[0, 3, 0], [0, 8, 0]], CVRP) == ([[3], [8]], None)  # depot listed
    assert validate.check_cvrp([0, 3, 0, 8, 0], CVRP) == ([[3], [8]], None)  # one flat list
    assert "exceed the vehicle capacity 10" in validate.check_cvrp([[3, 8]], CVRP)[1]
    assert "do not serve 8" in validate.check_cvrp([[3]], CVRP)[1]


def test_mis():
    assert validate.check_mis([3, 1], MIS) == ([1, 3], None)
    assert "share an edge" in validate.check_mis([1, 2], MIS)[1]
    assert validate.check_mis([], MIS) == ([], None)


def test_extract_code():
    reply = "Plan.\n```python\nprint(1)\n```\nAnd the full program:\n```python\nimport json\nprint(2)\n```"
    assert extract_code(reply) == "import json\nprint(2)\n"
    assert extract_code("no code here") is None
    assert extract_code("```py\nx = 1\n```") == "x = 1\n"


def test_lkh_reads_sections_appended_after_the_matrix(tmp_path):
    """The smoke test's programs appended FIXED_EDGES_SECTION after the matrix; with an EOF line there LKH ignored
    it. A pinned long edge must now be in the tour."""
    import random
    from llm_baselines.two_stage import runner
    from llm_baselines.two_stage.common import BASE_PROGRAMS
    rng = random.Random(0)
    nodes = [{"id": 100 + i, "x": rng.random(), "y": rng.random()} for i in range(30)]
    far = max(((a, b) for a in nodes for b in nodes), key=lambda p: (p[0]["x"] - p[1]["x"]) ** 2 + (p[0]["y"] - p[1]["y"]) ** 2)
    i, j = nodes.index(far[0]) + 1, nodes.index(far[1]) + 1
    code = open(BASE_PROGRAMS["tsp", "lkh"]).read()
    anchor = '            np.savetxt(f, weights, fmt="%d")\n'
    assert code.count(anchor) == 1
    code = code.replace(anchor, anchor + f'            f.write("FIXED_EDGES_SECTION\\n{i} {j}\\n-1\\n")\n')
    (tmp_path / "program.py").write_text(code)
    (tmp_path / "instance.json").write_text(json.dumps({"nodes": nodes}))
    res = runner.run(str(tmp_path / "program.py"), "tsp", str(tmp_path / "instance.json"), str(tmp_path / "run"), 2.0,
                     cores=[sorted(os.sched_getaffinity(0))[0]])
    assert res["status"] == "ok", res
    tour = res["solution"]
    edges = {frozenset((tour[k], tour[(k + 1) % len(tour)])) for k in range(len(tour))}
    assert frozenset((far[0]["id"], far[1]["id"])) in edges


def test_strip_paths():
    from llm_baselines.two_stage.runner import strip_paths
    tb = ('File "/projects/someproject/llm_two_stage/runs/x/work/tsp50_a00001/r0/program.py", line 3, in <module>\n'
          'File "/home/u/venv/lib/python3.12/site-packages/ortools/pywrapcp.py", line 9\n'
          "FileNotFoundError: [Errno 2] No such file or directory: '/gpfs/home/u/repo/LKH-3.0.13/LKH'")
    out = strip_paths(tb)
    assert "/" not in out, out
    assert 'File "program.py", line 3' in out and "'LKH'" in out and 'File "pywrapcp.py"' in out
    assert strip_paths("x = a/b/c + d[1]/e") == "x = a/b/c + d[1]/e"


def test_program_sees_only_its_files(tmp_path):
    """A program runs in a fresh directory with only program.py and instance.json, and its error reaches the LLM
    without any directory name."""
    from llm_baselines.two_stage import runner
    (tmp_path / "instance.json").write_text(json.dumps(TSP))
    (tmp_path / "program.py").write_text(
        "import os, sys\nprint('FILES', sorted(os.listdir('.')))\nprint('ARGS', sys.argv[1:])\n"
        "open('/nonexistent/dir/labels.json')\n")
    res = runner.run(str(tmp_path / "program.py"), "tsp", str(tmp_path / "instance.json"), str(tmp_path / "run"), 1.0,
                     cores=[sorted(os.sched_getaffinity(0))[0]])
    out = (tmp_path / "run" / "stdout.txt").read_text()
    assert "FILES ['instance.json', 'program.py']" in out, out
    assert "'--instance', 'instance.json'" in out, out
    assert res["status"] == "crash" and "labels.json" in res["error"], res
    assert not any(p in res["error"] for p in ("/nonexistent", "/tmp", "/projects", "/gpfs", "/home")), res["error"]


def test_prompt_has_sentence_only():
    """The prompt carries the sentence and the instance, never CondType, Extra or the label, with every solver."""
    for name in ("tsp", "cvrp", "mis"):
        path = SETS[name]["files"]["val"][0]
        with open(path) as fh:
            line = next(ln for ln in fh if " CondType 1 " not in ln and not ln.rstrip().endswith("CondType 1"))
        f = data.parse_mis(line) if name == "mis" else data.parse_routing(line)
        meta = data.meta_of(SETS[name]["problem"], f)
        for solver in SOLVERS[SETS[name]["problem"]]:
            msgs = prompts.base_messages(SETS[name]["problem"], meta["sentence"], data.program_instance(meta), solver)
            text = json.dumps(msgs)
            assert meta["sentence"] in msgs[1]["content"]
            assert "CondType" not in text and "Extra" not in text
            assert f["extra"] and json.dumps(f["extra"])[1:-1] not in text
            assert "label" not in msgs[1]["content"].lower()
            assert os.path.basename(path) not in text
            assert ("--threads K" in msgs[1]["content"]) == (solver == "gurobi")


if __name__ == "__main__":
    import inspect
    import pathlib
    import tempfile

    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(*([pathlib.Path(tempfile.mkdtemp())] if "tmp_path" in inspect.signature(fn).parameters else []))
            print("PASS", name)
