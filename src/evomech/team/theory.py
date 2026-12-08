import difflib
import re
from itertools import combinations
from math import factorial

import numpy as np

LAM = 0.15
VALID = 0.5
INVALID = 0.25
TIE = 1e-12


def normalise(x):
    x = np.asarray(x, dtype=float)
    total = x.sum()
    return x / total if total > 0 else np.full(len(x), 1 / max(len(x), 1))


def consensus(E, prior, lam=LAM, iters=200, tol=1e-10):
    """Program weights q and test weights w (each sums to 1) agreeing with each other, like CodeT / HITS.

    E is the (programs, tests) pass matrix and prior one weight per test, e.g. rep[owner] ** rho."""
    E = np.asarray(E, dtype=float)
    pi = normalise(prior)
    if E.size == 0:
        return normalise(np.zeros(E.shape[0])), normalise(np.zeros(E.shape[1]))
    w = pi
    for _ in range(iters):
        q = normalise(E @ w)
        new = (1 - lam) * normalise(E.T @ q) + lam * pi
        done = np.abs(new - w).max() < tol
        w = new
        if done:
            break
    return normalise(E @ w), w


def scores(E, w):
    """s[p]: weighted share of trusted tests program p passes, in [0, 1]."""
    return np.asarray(E, dtype=float) @ np.asarray(w, dtype=float)


def support(E, q):
    """a[t]: weighted share of programs that pass test t."""
    return np.asarray(q, dtype=float) @ np.asarray(E, dtype=float)


def test_labels(E, a):
    """(valid, useful, invalid) boolean arrays over tests; useful = valid and fails some program."""
    a = np.asarray(a, dtype=float)
    valid = a >= VALID
    return valid, valid & (np.asarray(E) == 0).any(axis=0), a < INVALID


def coalitions(n):
    return [frozenset(S) for k in range(n + 1) for S in combinations(range(n), k)]


def characteristic(E, w, prog_owner, test_owner, n):
    """v(S) for every coalition of the n agents: the trusted score of the program S would pick with its own tests."""
    E = np.asarray(E, dtype=float)
    w = np.asarray(w, dtype=float)
    s = E @ w
    v = {}
    for S in coalitions(n):
        progs = [p for p, o in enumerate(prog_owner) if o in S]
        tests = [t for t, o in enumerate(test_owner) if o in S]
        if not progs:
            v[S] = 0.0
            continue
        if not tests:
            v[S] = float(s[progs].mean())
            continue
        g = E[np.ix_(progs, tests)] @ w[tests]
        # choosing among ties at random, so the expected value is their mean
        v[S] = float(s[progs][g >= g.max() - TIE].mean())
    return v


def shapley(v, n):
    """Exact Shapley values from a characteristic function holding every coalition of range(n)."""
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for k in range(n):
            weight = factorial(k) * factorial(n - k - 1) / factorial(n)
            for S in combinations(others, k):
                S = frozenset(S)
                phi[i] += weight * (v[S | {i}] - v[S])
    return phi


def core(v, phi, n):
    """(stable, max excess, coalition reaching it) for the payoff phi; coalition is None when n < 2."""
    best, coalition = 0.0, None
    for S in coalitions(n):
        if 0 < len(S) < n:
            e = v[S] - sum(phi[i] for i in S)
            if coalition is None or e > best:
                best, coalition = e, S
    return best <= 1e-9, float(best), coalition


def strip_code(code):
    # shortcut: a '#' inside a string is cut too, fine for a similarity ratio
    lines = (re.sub(r"#.*", "", line).rstrip() for line in code.splitlines())
    return "\n".join(line for line in lines if line.strip())


def code_similarity(a, b):
    """difflib ratio of two programs with comments and blank lines removed."""
    return difflib.SequenceMatcher(None, strip_code(a), strip_code(b), autojunk=False).ratio()


def adoptions(final_programs, first_programs):
    """(i, j) pairs where agent i's final program is built on agent j's round-1 program."""
    out = []
    for i, final in enumerate(final_programs):
        if not final:
            continue
        own = code_similarity(final, first_programs[i]) if first_programs[i] else 0.0
        for j, first in enumerate(first_programs):
            if j != i and first:
                sim = code_similarity(final, first)
                if sim >= 0.8 and sim > own + 0.1:
                    out.append((i, j))
    return out


def payoffs(phi, useful, invalid, caught, adopted, bonus, fine, contract):
    """Per-agent breakdown dicts (shapley, bonus, fine, audit, contract, total) and the designer cost.

    useful and invalid count tests per agent, caught is 0/1 per agent, adopted comes from adoptions()."""
    rows = []
    for i, p in enumerate(phi):
        flow = contract * (sum(j == i for _, j in adopted) - sum(a == i for a, _ in adopted))
        row = {"shapley": 10 * float(p), "bonus": bonus * useful[i], "fine": fine * invalid[i],
               "audit": 3 * fine * caught[i], "contract": flow}
        row["total"] = row["shapley"] + row["bonus"] - row["fine"] - row["audit"] + row["contract"]
        rows.append(row)
    cost = sum(r["bonus"] for r in rows) - sum(r["fine"] + r["audit"] for r in rows)
    return rows, cost


def beta_prior(c, k=10):
    """Starting reputation: mean of a Beta prior worth k games at cooperation rate c."""
    return (1 + k * c) / (2 + k)


def hedge_update(rep, phi, v_n, delta, eta=1.0):
    """Discounted Hedge step on reputations aligned with phi. The caller rescales over every stored agent."""
    return np.asarray(rep, dtype=float) ** delta * np.exp(eta * np.asarray(phi, dtype=float) / max(v_n, 1e-9))


def medoid(texts, weights):
    """Index of the answer most like the others, argmax_i sum_{j != i} weights[j] * sim(i, j)."""
    best, pick = -1.0, None
    for i, a in enumerate(texts):
        total = sum(weights[j] * code_similarity(a, b) for j, b in enumerate(texts) if j != i)
        if total > best:
            best, pick = total, i
    return pick


def pick_team_answer(s, rep_by_index):
    """Index of the best program by s, ties broken by higher reputation, then lower index."""
    if len(s) == 0:
        return None
    top = max(s)
    return max((p for p in range(len(s)) if s[p] >= top - TIE), key=lambda p: (rep_by_index[p], -p))
