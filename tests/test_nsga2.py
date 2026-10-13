from evomech.nsga2 import crowding_distance, dominates, non_dominated_sort, run, select_survivors


def test_dominates():
    assert dominates((1, 1), (2, 2))
    assert dominates((1, 2), (1, 3))
    assert not dominates((1, 1), (1, 1))
    assert not dominates((1, 3), (2, 2))


def test_fronts():
    objs = [(1, 4), (2, 2), (4, 1), (3, 3), (5, 5)]
    assert [sorted(f) for f in non_dominated_sort(objs)] == [[0, 1, 2], [3], [4]]


def test_crowding_keeps_extremes():
    objs = [(0, 3), (1, 2), (1.1, 1.9), (3, 0)]
    d = crowding_distance(objs, [0, 1, 2, 3])
    assert d[0] == d[3] == float("inf")
    assert d[1] > 0 and d[2] > 0
    keep = select_survivors(objs, 3)
    assert 0 in keep and 3 in keep


def test_finds_the_front_of_a_known_problem():
    # Schaffer's problem: f1 = x^2, f2 = (x - 2)^2, Pareto set is 0 <= x <= 2
    def evaluate(pop):
        return [(x[0] ** 2, (x[0] - 2) ** 2) for x in pop]
    pop, objs = run(evaluate, [(-10, 10)], pop_size=20, generations=30, seed=1)
    assert all(-0.05 <= x[0] <= 2.05 for x in pop)
    assert max(x[0] for x in pop) - min(x[0] for x in pop) > 1.5


def test_same_seed_same_result():
    def evaluate(pop):
        return [(sum(v * v for v in x), sum((v - 1) ** 2 for v in x)) for x in pop]
    a = run(evaluate, [(0, 1)] * 3, pop_size=8, generations=5, seed=3)
    b = run(evaluate, [(0, 1)] * 3, pop_size=8, generations=5, seed=3)
    assert a == b


def test_initial_genomes_are_used():
    seen = []

    def evaluate(pop):
        seen.extend(pop)
        return [(x[0], 1 - x[0]) for x in pop]
    run(evaluate, [(0, 1)], pop_size=4, generations=0, initial=[[0.25], [0.75]])
    assert seen[:2] == [[0.25], [0.75]] and len(seen) == 4


def test_no_duplicate_genomes():
    def evaluate(pop):
        return [(x[0], 1 - x[0]) for x in pop]
    pop, _ = run(evaluate, [(0, 1)], pop_size=6, generations=10, initial=[[0.5]] * 3)
    # only the three seeded copies can repeat; children never copy a known genome
    assert len({tuple(x) for x in pop}) >= len(pop) - 2
