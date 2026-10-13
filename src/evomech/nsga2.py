"""A small NSGA-II (Deb et al. 2002) for real-valued genomes.

All objectives are minimised. The evaluation is left to the caller, so the
same code works with scripted or LLM agents. Variation uses SBX crossover and
polynomial mutation with the usual settings from the paper.
"""

import random


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_sort(objs):
    """Indices of objs split into fronts, best front first."""
    beats = [[] for _ in objs]
    beaten_by = [0] * len(objs)
    fronts = [[]]
    for p in range(len(objs)):
        for q in range(len(objs)):
            if dominates(objs[p], objs[q]):
                beats[p].append(q)
            elif dominates(objs[q], objs[p]):
                beaten_by[p] += 1
        if beaten_by[p] == 0:
            fronts[0].append(p)
    while fronts[-1]:
        nxt = []
        for p in fronts[-1]:
            for q in beats[p]:
                beaten_by[q] -= 1
                if beaten_by[q] == 0:
                    nxt.append(q)
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs, front):
    dist = {i: 0.0 for i in front}
    for m in range(len(objs[front[0]])):
        order = sorted(front, key=lambda i: objs[i][m])
        lo, hi = objs[order[0]][m], objs[order[-1]][m]
        dist[order[0]] = dist[order[-1]] = float("inf")
        if hi == lo:
            continue
        for k in range(1, len(order) - 1):
            dist[order[k]] += (objs[order[k + 1]][m] - objs[order[k - 1]][m]) / (hi - lo)
    return dist


def select_survivors(objs, size):
    """Elitist selection: whole fronts first, the last one cut by crowding distance."""
    chosen = []
    for front in non_dominated_sort(objs):
        if len(chosen) + len(front) <= size:
            chosen += front
        else:
            dist = crowding_distance(objs, front)
            chosen += sorted(front, key=lambda i: -dist[i])[:size - len(chosen)]
            break
    return chosen


def tournament(objs, rng):
    rank, crowd = {}, {}
    for r, front in enumerate(non_dominated_sort(objs)):
        crowd.update(crowding_distance(objs, front))
        for i in front:
            rank[i] = r

    def pick():
        a, b = rng.sample(range(len(objs)), 2)
        if rank[a] != rank[b]:
            return a if rank[a] < rank[b] else b
        return a if crowd[a] >= crowd[b] else b
    return pick


def sbx(x1, x2, eta, rng):
    c1, c2 = [], []
    for a, b in zip(x1, x2):
        u = rng.random()
        beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta + 1))
        c1.append(0.5 * ((1 + beta) * a + (1 - beta) * b))
        c2.append(0.5 * ((1 - beta) * a + (1 + beta) * b))
    return c1, c2


def mutate(x, bounds, eta, rate, rng):
    out = []
    for v, (lo, hi) in zip(x, bounds):
        if rng.random() < rate:
            u = rng.random()
            delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            v += delta * (hi - lo)
        out.append(min(max(v, lo), hi))
    return out


def random_population(bounds, size, rng):
    return [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(size)]


def make_children(pop, objs, bounds, rng, crossover=0.9, eta_c=15, eta_m=20):
    pick = tournament(objs, rng)
    rate = 1 / len(bounds)
    children = []
    while len(children) < len(pop):
        p1, p2 = pop[pick()], pop[pick()]
        c1, c2 = sbx(p1, p2, eta_c, rng) if rng.random() < crossover else (list(p1), list(p2))
        children += [mutate(c1, bounds, eta_m, rate, rng), mutate(c2, bounds, eta_m, rate, rng)]
    return children[:len(pop)]


def run(evaluate, bounds, pop_size, generations, seed=0, on_generation=None, initial=(), repair=None):
    """evaluate(list of genomes) -> list of objective tuples. Returns the final population.

    initial: known genomes to put in the first population, the rest is random.
    repair: optional function applied to every new genome before it is evaluated.
    """
    repair = repair or (lambda x: x)
    rng = random.Random(seed)
    pop = [list(x) for x in initial][:pop_size]
    pop += [repair(x) for x in random_population(bounds, pop_size - len(pop), rng)]
    objs = evaluate(pop)
    if on_generation:
        on_generation(0, pop, objs)
    for g in range(1, generations + 1):
        # drop children that copy a genome already in the population (as pymoo does)
        known = {tuple(x) for x in pop}
        children = [repair(c) for c in make_children(pop, objs, bounds, rng)]
        children = [c for c in children if not (tuple(c) in known or known.add(tuple(c)))]
        pop, objs = pop + children, objs + (evaluate(children) if children else [])
        keep = select_survivors(objs, pop_size)
        pop, objs = [pop[i] for i in keep], [objs[i] for i in keep]
        if on_generation:
            on_generation(g, pop, objs)
    return pop, objs
