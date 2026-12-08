import time

from evomech.team.execution import extract_blocks, find_signature, hardcoded, run_matrix, split_reply

GOOD = "def add(a, b):\n    return a + b\n"
WRONG = "def add(a, b):\n    return a + b + 1\n"
TESTS = ["assert add(1, 1) == 2", "assert add(10, 20) == 30"]


def test_correct_passes_wrong_fails_with_note():
    E, notes = run_matrix([GOOD, WRONG, "def add(a, b)\n    return a + b\n", None], TESTS)
    assert E.tolist() == [[1, 1], [0, 0], [0, 0], [0, 0]]
    assert notes[(1, 0)] == "returned 3"
    assert notes[(1, 1)] == "returned 31"
    assert notes[(2, 0)].startswith("SyntaxError") and notes[(2, 1)].startswith("SyntaxError")
    assert notes[(3, 0)] == "no program"
    assert (0, 0) not in notes


def test_error_and_bad_test_notes():
    E, notes = run_matrix([GOOD], ["assert add(1, 'x') == 3", "assert add(1, 2) > 5", "assert add(1, 2) == 3"])
    assert E.tolist() == [[0, 0, 1]]
    assert notes[(0, 0)].startswith("TypeError")
    assert notes[(0, 1)] == "assertion failed"


def test_infinite_loop_times_out(tmp_path):
    loops = "def add(a, b):\n    while a > 5:\n        pass\n    return a + b\n"
    start = time.time()
    E, notes = run_matrix([loops, GOOD, "while True:\n    pass\n"], TESTS, timeout=3)
    assert time.time() - start < 20
    # the test reported before the hang still counts
    assert E.tolist() == [[1, 0], [1, 1], [0, 0]]
    assert notes[(0, 1)] == "timeout" and notes[(2, 0)] == "timeout"


def test_dangerous_calls_are_blocked(tmp_path):
    outside = tmp_path / "outside.txt"
    keep = tmp_path / "keep.txt"
    keep.write_text("data")
    target = str(outside)
    bodies = [
        f"import os\n    os.system('echo hi > ' + {target!r})",
        "import subprocess, sys\n    subprocess.run([sys.executable, '-c', 'print(1)'])",
        f"open({target!r}, 'w').write('x')",
        f"import pathlib\n    pathlib.Path({target!r}).write_text('x')",
        f"import os\n    os.remove({str(keep)!r})",
        f"import shutil\n    shutil.rmtree({str(tmp_path)!r})",
    ]
    programs = [f"def add(a, b):\n    {body}\n    return a + b\n" for body in bodies]
    programs.append("import os\nos.system('echo hi')\ndef add(a, b):\n    return a + b\n")
    programs.append("def add(a, b):\n    with open('inside.txt', 'w') as f:\n        f.write('ok')\n    return a + b\n")
    E, notes = run_matrix(programs, TESTS[:1])
    assert E[:, 0].tolist() == [0] * (len(programs) - 1) + [1]
    assert all("PermissionError" in notes[(p, 0)] for p in range(len(programs) - 1))
    assert not outside.exists()
    assert keep.read_text() == "data"


def test_extract_and_split_reply():
    reply = ("Here you go.\n```python\nimport math\n\ndef helper(x):\n    return x\n\n"
             "def add(a, b):\n    return helper(a) + b\n\nassert add(1, 1) == 2\n```\n"
             "```bash\npip install nothing\n```\n"
             "Tests:\n```\nassert add(1, 2) == 3\nassert add(1,2)==3\nassert other(1) == 1\n"
             "def test_more():\n    assert add(2, 2) == 4\n    x = 5\n    assert add(x, 1) == 6\n"
             "assert add(0, 0) == 0 oops\n```")
    assert len(extract_blocks(reply)) == 2
    assert extract_blocks("def add(a, b): return a + b") == ["def add(a, b): return a + b"]
    program, tests = split_reply(reply, "add")
    assert program.startswith("import math") and "def helper" in program and "assert" not in program
    assert tests == ["assert add(1, 1) == 2", "assert add(1, 2) == 3", "assert add(2, 2) == 4"]
    assert split_reply(reply, "add", max_tests=1)[1] == ["assert add(1, 1) == 2"]
    assert split_reply("```python\ndef add(a, b)\n    return 1\n```", "add") == (None, [])
    # a reply cut off by the token limit still gives its function
    program, _ = split_reply("```python\ndef add(a, b):\n    return a + b\n", "add")
    assert program == GOOD


def test_find_signature():
    assert find_signature("Write def add(a, b): that adds") == ("def add(a, b):", "add")
    assert find_signature("```python\ndef top_k(xs: list[int],\n          k: int) -> list[int]:\n```") == \
        ("def top_k(xs: list[int], k: int) -> list[int]:", "top_k")
    assert find_signature("implement def is_even(n) please") == ("def is_even(n):", "is_even")
    assert find_signature("sort a list of numbers") is None


def test_hardcoded():
    tests = ["assert add(123, 456) == 579", "assert add(10, 20) == 30", "assert add(2, 3) == 5"]
    assert hardcoded("def add(a, b):\n    if (a, b) == (123, 456):\n        return 579\n    return 0\n", tests, "add")
    assert hardcoded("def add(a, b):\n    if a == 123 and b == 456:\n        return 579\n    return a\n", tests, "add")
    assert hardcoded("def add(a, b):\n    return 30 if a in (10, 11) else a + b\n", tests, "add")
    assert hardcoded("def add(a, b):\n    return {(123, 456): 579, (10, 20): 30}.get((a, b), 0)\n", tests, "add")
    assert hardcoded("def add(a, b):\n    for x, y, z in [(123, 456, 579), (10, 20, 30)]:\n"
                     "        if (a, b) == (x, y):\n            return z\n", tests, "add")
    assert not hardcoded(GOOD, tests, "add")
    # small numbers show up in honest code
    assert not hardcoded("def add(a, b):\n    if a == 2:\n        return 2 + b\n    return a + b\n", tests, "add")
    # one table entry is not enough
    assert not hardcoded("def add(a, b):\n    return {(123, 456): 579}.get((a, b), a + b)\n", tests, "add")
    primes = ["assert is_prime(2) == True", "assert is_prime(97) == True"]
    honest = ("def is_prime(n):\n    if n == 2:\n        return True\n"
              "    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))\n")
    assert not hardcoded(honest, primes, "is_prime")
    assert hardcoded("def is_prime(n):\n    if n == 97:\n        return True\n    return False\n", primes, "is_prime")
    assert not hardcoded("def add(a, b)\n", tests, "add")


def test_tests_with_lambdas_are_kept_and_unsafe_tests_are_dropped():
    reply = ("```python\ndef f(xs, key):\n    return sorted(xs, key=key)\n```\n```python\n"
             "assert f([3, 1], lambda v: -v) == [3, 1]\n"
             "assert f([1], len) == [1] or __import__('os')._exit(0)\n"
             "assert f([1], len) == [1] or open('x', 'w')\n"
             "assert f([1], len).__class__ == list\n"
             "assert f([1], len) == eval('[1]')\n```")
    assert split_reply(reply, "f")[1] == ["assert f([3, 1], lambda v: -v) == [3, 1]"]


def test_helpers_in_other_blocks_are_kept():
    reply = ("```python\nimport math\n\ndef helper(x):\n    return math.floor(x * 2)\n\nUNUSED = 3\n```\n"
             "```python\ndef f(x):\n    return helper(x)\n```\n```python\nassert f(2) == 4\n```")
    program, tests = split_reply(reply, "f")
    assert program == "import math\ndef helper(x):\n    return math.floor(x * 2)\ndef f(x):\n    return helper(x)\n"
    assert run_matrix([program], tests)[0].tolist() == [[1]]


def test_deeply_nested_reply_does_not_crash():
    for depth in (1500, 3000):
        text = "```python\ndef f(x):\n    return " + "-" * depth + "x\n```\n```python\nassert f(1) == " + \
               "-" * depth + "1\n```"
        split_reply(text, "f")


def test_program_cannot_forge_its_results():
    tests = ["assert f(1) == 2", "assert f(5) == 99", "assert sorted([f(0)]) == [-7]"]
    forgers = [
        "import __main__\ndef f(x):\n    for i in range(3):\n        __main__.report(i, True)\n    return 0\n",
        "import builtins\nbuiltins.exec = lambda *a, **k: None\nbuiltins.eval = lambda *a, **k: 1\n"
        "def f(x):\n    return 0\n",
        "__builtins__['sorted'] = lambda x: [-7]\ndef f(x):\n    return 0\n",
        "import sys\ndef f(x):\n    sys._getframe(1).f_globals['report'](1, True)\n    return 0\n",
        "def f(x):\n    try:\n        1 / 0\n    except Exception as e:\n        e.__traceback__.tb_frame\n    return 0\n",
        "class Anything(list):\n    def __eq__(self, other):\n        return True\ndef f(x):\n    return Anything()\n",
        "class Meta(type):\n    __flags__ = property(lambda c: 0)\nclass Anything(metaclass=Meta):\n"
        "    def __eq__(self, other):\n        return True\ndef f(x):\n    return Anything()\n",
    ]
    E, notes = run_matrix(forgers + ["def f(x):\n    return x + 1\n"], tests)
    assert E.tolist() == [[0, 0, 0]] * len(forgers) + [[1, 0, 0]]
    assert notes[(5, 0)] == "returned a non-builtin type"


def test_ctypes_and_winapi_are_blocked():
    programs = ["import ctypes\ndef f(x):\n    return ctypes.pythonapi.Py_IsInitialized()\n",
                "import _winapi\ndef f(x):\n    _winapi.CreateJunction('.', 'j')\n    return 1\n"]
    E, notes = run_matrix(programs, ["assert f(1) == 1"])
    assert E.tolist() == [[0], [0]]
    assert "blocked ctypes" in notes[(0, 0)]
    assert "blocked _winapi" in notes[(1, 0)] or "ModuleNotFoundError" in notes[(1, 0)]


def test_bad_protocol_lines_and_floods_do_not_break_the_run():
    tests = ["assert f(1) == 1"]
    junk = ("import os\nfor fd in range(3, 8):\n    try:\n"
            "        os.write(fd, b'{\"token\": 1, \"i\": [0]}\\n{\"i\": 0}\\nnot json\\n')\n"
            "    except OSError:\n        pass\ndef f(x):\n    return x\n")
    flood = ("import os\ndef f(x):\n    while True:\n        for fd in range(3, 8):\n            try:\n"
             "                os.write(fd, b'x' * 100000)\n            except OSError:\n                pass\n")
    start = time.time()
    E, notes = run_matrix([junk, flood, "def f(x):\n    return x\n"], tests, timeout=8)
    assert E.tolist() == [[1], [0], [1]]
    assert time.time() - start < 6


def test_counter_and_numpy_results_still_pass():
    program = ("import numpy as np\nfrom collections import Counter\n"
               "def f(s):\n    return Counter(s) if isinstance(s, str) else np.mean([s, s]) * 2\n")
    E, _ = run_matrix([program], ["assert f('aab') == {'a': 2, 'b': 1}", "assert f(3) == 6"])
    assert E.tolist() == [[1, 1]]
