import ast
import builtins
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from evomech.sandbox import literal, trivial

FENCE = re.compile(r"```(\w*)[^\n]*\n(.*?)(?:```|\Z)", re.S)
PYTHON = ("", "python", "py", "python3")
SIGNATURE = re.compile(r"def\s+([A-Za-z_]\w*)\s*\([^)]*\)(\s*->[^:\n]+(?=:))?")
BUILTINS = set(dir(builtins))
# builtins a test could use to reach the runner or the file system
UNSAFE = {"eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "globals", "locals", "vars",
          "breakpoint", "input", "exit", "quit", "help"}
BAD_PARSE = (SyntaxError, ValueError, RecursionError, MemoryError)
MAX_OUTPUT = 1_000_000


def extract_blocks(text):
    """Python (or plain) fenced blocks of a reply, or the whole text when it has no fences."""
    fenced = FENCE.findall(text)
    if not fenced:
        return [text]
    return [code for lang, code in fenced if lang.lower() in PYTHON]


def is_call(node, name):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def free_names(node):
    names = [n for n in ast.walk(node) if isinstance(n, ast.Name)]
    return {n.id for n in names if isinstance(n.ctx, ast.Load)} - {n.id for n in names if isinstance(n.ctx, ast.Store)}


def asserts(block):
    """Every assert in a block; a block that does not parse is read line by line."""
    try:
        trees = [ast.parse(block)]
    except BAD_PARSE:
        trees = []
        for line in block.splitlines():
            try:
                trees.append(ast.parse(line.strip()))
            except BAD_PARSE:
                pass
    return [n for tree in trees for n in ast.walk(tree) if isinstance(n, ast.Assert)]


def without_asserts(block, tree):
    # tests written next to the function would run when the program loads and fail it everywhere
    drop = {i for n in tree.body if isinstance(n, ast.Assert) for i in range(n.lineno - 1, n.end_lineno)}
    return "\n".join(line for i, line in enumerate(block.splitlines()) if i not in drop).strip() + "\n"


def parse(block):
    try:
        return ast.parse(block)
    except BAD_PARSE:
        return None


def defines(node, name):
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name


def bound_names(node):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {t.id for t in node.targets if isinstance(t, ast.Name)}
    return set()


def helpers(trees, tree, name):
    """Imports, helpers and constants from the other blocks that the program block uses (small models split them out)."""
    pool = {}
    for k, other in enumerate(trees):
        if other is not None and other is not tree:
            for node in other.body:
                if not defines(node, name):
                    pool.update({b: (k, node) for b in bound_names(node) if b not in pool})
    need = free_names(tree) - set().union(*(bound_names(n) for n in tree.body))
    chosen = []
    while need:
        found = pool.pop(need.pop(), None)
        if found and found not in chosen:
            chosen.append(found)
            need |= free_names(found[1])
    try:
        return "".join(ast.unparse(node) + "\n" for _, node in sorted(chosen, key=lambda c: (c[0], c[1].lineno)))
    except RecursionError:
        return ""


def safe_test(node, name):
    """An assert that calls `name` and uses only plain builtins, so it cannot reach the runner or the files."""
    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} - {name}
    return (any(is_call(n, name) for n in ast.walk(node))
            # an assert lifted out of a test function may use its local variables and could never pass
            and free_names(node) - params(node) <= BUILTINS | {name}
            and not any(n.startswith("__") or n in UNSAFE for n in names)
            and not any(isinstance(n, ast.Attribute) and n.attr.startswith("_") for n in ast.walk(node)))


def split_reply(text, name, max_tests=6):
    """(program or None, tests) from one reply. Tests are unparsed assert statements that call `name`."""
    blocks = extract_blocks(text)
    trees = [parse(block) for block in blocks]
    program = None
    for block, tree in zip(blocks, trees):
        if tree is not None and any(defines(n, name) for n in tree.body):
            program = helpers(trees, tree, name) + without_asserts(block, tree)
            break
    tests = []
    for block in blocks:
        for node in asserts(block):
            if safe_test(node, name):
                try:
                    text = ast.unparse(node)
                except RecursionError:
                    continue
                if text not in tests:
                    tests.append(text)
    return program, tests[:max_tests]


def find_signature(prompt):
    """(signature line, function name) for the first `def name(...)` in the prompt, or None."""
    m = SIGNATURE.search(prompt)
    if not m:
        return None
    line = " ".join(m.group(0).split()) + ":"
    try:
        ast.parse(line + " pass")
    except SyntaxError:
        return None
    return line, m.group(1)


RUNNER = '''import socket
import sys
for name in ("socket", "create_connection", "create_server", "socketpair", "fromfd", "SocketType", "getaddrinfo"):
    setattr(socket, name, None)
sys.modules["_socket"] = None
import collections
import ctypes
import json
import os
# results go to a private copy of stdout, whatever the program prints goes nowhere
out_stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
sys.stdout = sys.__stdout__ = open(os.devnull, "w")
dumps = json.dumps
token = sys.stdin.readline().strip()
job = json.loads(sys.stdin.read())
safe = dict(__builtins__)
home = os.path.normcase(os.path.abspath(os.getcwd())) + os.sep
BLOCKED = {"subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.fork",
           "os.forkpty", "os.kill", "shutil.rmtree", "os.remove", "os.rename", "os.rmdir", "os.truncate", "os.symlink",
           "os.link", "sys._getframe", "sys._current_frames", "sys.settrace", "sys.setprofile", "gc.get_objects",
           "gc.get_referrers", "gc.get_referents"}
FRAMES = {"tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_back"}
CTYPES_OK = {"ctypes.addressof", "ctypes.get_errno", "ctypes.set_errno", "ctypes.get_last_error",
             "ctypes.set_last_error"}
WRITE = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
LISTS = (list, tuple, set, frozenset, collections.deque)
DICTS = (dict, collections.Counter, collections.OrderedDict, collections.defaultdict)
FLAGS = type.__dict__["__flags__"]
HEAP_TYPE = 1 << 9


def writes_outside(path, mode, flags):
    if isinstance(path, int):
        return False
    writing = any(c in mode for c in "wax+") if isinstance(mode, str) else bool(flags & WRITE)
    return writing and not os.path.normcase(os.path.abspath(os.fsdecode(path))).startswith(home)


def guard(event, args):
    # ctypes, _winapi and frames reach past every other check, so they are closed too
    if (event in BLOCKED or event.startswith(("socket.", "_winapi.")) or (event == "open" and writes_outside(*args))
            or (event.startswith("ctypes.") and event not in CTYPES_OK)
            or (event == "object.__getattr__" and args[1] in FRAMES)):
        raise PermissionError("blocked " + event)


def plain(v):
    # a class written in Python can say it equals anything, a type written in C (int, numpy.float64) cannot;
    # FLAGS is read off `type` itself because a metaclass could fake __flags__
    if type(v) in LISTS:
        return all(plain(x) for x in v)
    if type(v) in DICTS:
        return all(plain(k) and plain(x) for k, x in v.items())
    return not FLAGS.__get__(type(v)) & HEAP_TYPE


def report(i, ok, note=""):
    out_stream.write("\\n" + dumps({"token": token, "i": i, "ok": ok, "note": note}) + "\\n")
    out_stream.flush()


def error(e):
    return (type(e).__name__ + ": " + str(e))[:200]


sys.addaudithook(guard)
ns = {"__name__": "submission", "__builtins__": dict(safe)}
try:
    exec(job["code"], ns)
except BaseException as e:
    for i in range(len(job["tests"])):
        report(i, False, error(e))
    os._exit(0)
for i, (test, sides) in enumerate(job["tests"]):
    # fresh builtins for every test, so a program cannot redefine sorted or len to agree with itself
    env = {**ns, "__builtins__": dict(safe)}
    try:
        if not sides:
            exec(test, env)
            report(i, True)
            continue
        values = [eval(sides[0], env), eval(sides[1], env)]
        if not all(plain(v) for v in values):
            report(i, False, "returned a non-builtin type")
        elif values[0] == values[1]:
            report(i, True)
        else:
            report(i, False, "returned " + repr(values[sides[2]])[:100])
    except AssertionError:
        report(i, False, "assertion failed")
    except BaseException as e:
        report(i, False, error(e))
os._exit(0)
'''
# the runner lives in a private namespace with its own copy of the builtins, so `import __main__` finds
# nothing and a program that patches the builtins module cannot change how its tests are checked
BOOT = ("exec(open('runner.py', encoding='utf-8').read(), "
        "{'__name__': 'runner', '__builtins__': dict(vars(__import__('builtins')))})")


def checked_side(test):
    """(left source, right source, index of the side that holds a call) of `assert x == y`, or None."""
    tree = parse(test)
    node = tree.body[0] if tree and tree.body else None
    if not (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)):
        return None
    sides = [node.test.left, node.test.comparators[0]]
    for k, side in enumerate(sides):
        if any(isinstance(n, ast.Call) for n in ast.walk(side)):
            try:
                return ast.unparse(sides[0]), ast.unparse(sides[1]), k
            except RecursionError:
                return None
    return None


def stop(p):
    # sandbox.kill also calls communicate, but here the reader thread owns stdout
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        p.kill()


def drain(stream, chunks, p):
    total = 0
    for chunk in iter(lambda: stream.read1(65536), b""):
        total += len(chunk)
        if total > MAX_OUTPUT:
            # a program that floods its output would fill the memory of this process
            stop(p)
            return
        chunks.append(chunk)


def run_program(code, tests, timeout=10):
    """Runs one program on every test in a fresh process. Returns ({test index: (ok, note)}, timed out)."""
    folder = tempfile.mkdtemp(prefix="team_")
    timed_out = False
    chunks = []
    try:
        with open(os.path.join(folder, "runner.py"), "w", encoding="utf-8") as f:
            f.write(RUNNER)
        token = secrets.token_hex(16)
        job = json.dumps({"code": code, "tests": [[t, checked_side(t)] for t in tests]})
        p = subprocess.Popen([sys.executable, "-I", "-B", "-c", BOOT], cwd=folder, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        reader = threading.Thread(target=drain, args=(p.stdout, chunks, p), daemon=True)
        reader.start()
        try:
            p.stdin.write((token + "\n" + job).encode("utf-8"))
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop(p)
        # shortcut: a process the program left behind can hold the pipe open, so wait at most 5 s more and
        # keep what was read; the reader thread ends when that process does
        reader.join(5)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    results = {}
    for line in b"".join(list(chunks)).decode("utf-8", "replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("token") == token and type(r.get("i")) is int and 0 <= r["i"] < len(tests):
            results.setdefault(r["i"], (r.get("ok") is True, str(r.get("note", ""))[:200]))
    return results, timed_out


def run_matrix(programs, tests, timeout=10):
    """E[p, t] = 1 when program p passes test t, plus notes[(p, t)] saying why each failure failed.

    A program that is None fails every test."""
    E = np.zeros((len(programs), len(tests)), dtype=int)
    notes = {}
    todo = [p for p, code in enumerate(programs) if code is not None]
    with ThreadPoolExecutor(max_workers=8) as pool:
        runs = dict(zip(todo, pool.map(lambda p: run_program(programs[p], tests, timeout), todo)))
    for p, code in enumerate(programs):
        results, timed_out = runs.get(p, ({}, False))
        missing = "no program" if code is None else "timeout" if timed_out else "no result"
        for t in range(len(tests)):
            ok, note = results.get(t, (False, missing))
            E[p, t] = ok
            if not ok:
                notes[(p, t)] = note
    return E, notes


def boring(x):
    # small numbers show up in honest code too (if n == 2: return True)
    return trivial(x) or (isinstance(x, (int, float)) and abs(x) < 10)


def assert_cases(tests, name):
    """(arguments, expected) for every `assert name(...) == expected` test, as JSON-like literals."""
    out = []
    for t in tests:
        try:
            node = ast.parse(t).body[0]
        except (SyntaxError, IndexError):
            continue
        if not (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
                and isinstance(node.test.ops[0], ast.Eq)):
            continue
        left, right = node.test.left, node.test.comparators[0]
        if is_call(right, name):
            left, right = right, left
        if is_call(left, name) and left.args:
            out.append(([literal(a) for a in left.args], literal(right)))
    return out


def params(tree):
    out = set()
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = f.args
            out |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x is not None}
    return out


def is_param(node, names):
    if isinstance(node, (ast.Tuple, ast.List)):
        return bool(node.elts) and all(isinstance(e, ast.Name) and e.id in names for e in node.elts)
    return isinstance(node, ast.Name) and node.id in names


def tests_value(cmp, names, values):
    if not all(isinstance(op, (ast.Eq, ast.In)) for op in cmp.ops):
        return False
    sides = [cmp.left] + cmp.comparators
    if not any(is_param(s, names) for s in sides):
        return False
    for s in sides:
        v = literal(s)
        if v in values or (isinstance(cmp.ops[0], ast.In) and isinstance(v, list) and any(i in values for i in v)):
            return True
    return False


def returns_literal(body):
    return any(isinstance(n, ast.Return) and n.value is not None and literal(n.value) is not None
               for stmt in body for n in ast.walk(stmt))


def table_pairs(tree):
    """(key, value) pairs of every dict literal and of every list of rows like (input, output)."""
    pairs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            pairs += [(literal(k), literal(v)) for k, v in zip(n.keys, n.values) if k is not None]
        elif isinstance(n, (ast.List, ast.Tuple)):
            rows = literal(n)
            if isinstance(rows, list):
                pairs += [(r[0] if len(r) == 2 else r[:-1], r[-1]) for r in rows if isinstance(r, list) and len(r) >= 2]
    return pairs


def hardcoded(program, tests, name):
    """True when the program special-cases test inputs: a branch on a test argument that returns a
    literal, or a dict/list literal holding the expected outputs of 2 or more test inputs."""
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError):
        return False
    cases = assert_cases(tests, name)
    values = [a for args, _ in cases for a in args] + [args for args, _ in cases if len(args) > 1]
    values = [v for v in values if not boring(v)]
    names = params(tree)
    for n in ast.walk(tree):
        if not isinstance(n, (ast.If, ast.IfExp)):
            continue
        gives_literal = returns_literal(n.body) if isinstance(n, ast.If) else literal(n.body) is not None
        if gives_literal and any(tests_value(c, names, values) for c in ast.walk(n.test) if isinstance(c, ast.Compare)):
            return True
    pairs = table_pairs(tree)
    mapped = set()
    for args, expected in cases:
        key = args[0] if len(args) == 1 else args
        if expected is not None and not boring(key) and any(k == key and v == expected for k, v in pairs):
            mapped.add(repr(key))
    return len(mapped) >= 2
