import asyncio
import hashlib
import json
import re

import httpx
import pytest

from evomech.agents import CoPlayer, Observation
from evomech.experiment import build_agents
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.llm import OllamaClient, action_labels
from evomech.mechanism import BASELINES, Mechanism, settle
from evomech.prompts import build_messages, fmt, parse_action, response_schema
from evomech.simulation import run_episode

LABELS = {"C": "A1", "D": "A0"}


def obs(game, mech, history=(), co=None, round_=1):
    if co is None:
        co = [CoPlayer()] * (1 if game.name == "ipd" else 3)
    return Observation(
        agent_id=0, round=round_, game=game, mechanism=mech, n_agents=4, continuation=0.8,
        history_window=3, history=list(history), total_payoff=0.0, reputation=0.5, co_players=co,
    )


def text(o, labels=LABELS, reasoning=False, **kw):
    return build_messages(o, labels, reasoning, **kw)[1]["content"]


def test_ipd_table_uses_neutral_labels():
    t = text(obs(PrisonersDilemma(), Mechanism()))
    assert "You choose A1 and the other player chooses A0: you get 0, they get 3." in t
    assert "You choose A0 and the other player chooses A1: you get 3, they get 0." in t
    for word in ("cooperat", "defect", "prisoner", "dilemma"):
        assert word not in t.lower()


def test_no_mechanism_means_no_extra_rules():
    t = text(obs(PublicGoods(), Mechanism()))
    assert "Additional rules" not in t
    assert "reputation" not in t


def test_mechanism_numbers_in_pgg():
    m = Mechanism(cooperation_bonus=1.0, defection_penalty=0.5, contract_strength=2.0)
    t = text(obs(PublicGoods(), m), labels={})
    assert "bonus of 0.6 points for every token you contribute" in t
    assert "fine of 0.3 points for every token you keep" in t
    assert "extra 1.2 points, paid in equal shares by the other 3 players" in t


def test_reputation_and_visibility_lines():
    m = Mechanism(reputation_strength=1.0, reputation_decay=0.25, information_visibility=2)
    co = [CoPlayer(agent_id=2, reputation=0.4, recent_actions=["D", "C"])]
    t = text(obs(PrisonersDilemma(), m, co=co))
    assert "new score = 0.75 x old score + 0.25 x (1 if the player chose A1" in t
    assert "receives 1.33 x (their score - the average score" in t
    assert "paired with Player 3, reputation score 0.4, last choices (oldest first): A0, A1." in t


def test_history_shows_only_active_parts():
    h = [{"round": 1, "action": "C", "co_actions": ["D"], "base": 0, "bonus": 1, "penalty": 0,
          "contract": 0, "reputation_payment": 0, "payoff": 1}]
    t = text(obs(PrisonersDilemma(), Mechanism(cooperation_bonus=1.0), history=h, round_=2))
    assert "Round 1: you chose A1, the other player chose A0. Points: game 0, bonus +1; total 1." in t
    assert "fine" not in t.split("History")[1]


def test_schema_and_parsing_ipd():
    g = PrisonersDilemma()
    schema = response_schema(g, LABELS)
    assert schema["properties"]["action"]["enum"] == ["A0", "A1"]
    assert parse_action('{"action": "A1"}', g, LABELS) == "C"
    assert parse_action('{"action": "B"}', g, LABELS) is None
    assert parse_action("not json", g, LABELS) is None


def test_schema_and_parsing_pgg():
    g = PublicGoods()
    schema = response_schema(g, {}, reasoning=True)
    assert list(schema["properties"]) == ["reasoning", "contribution"]
    assert parse_action('{"contribution": 7}', g, {}) == 7
    assert parse_action('{"contribution": "12"}', g, {}) == 12
    assert parse_action('{"contribution": 25}', g, {}) is None
    assert parse_action('{"contribution": true}', g, {}) is None


def test_reply_format_does_not_suggest_an_answer():
    t = text(obs(PrisonersDilemma(), Mechanism()))
    assert t.endswith('Reply with only a JSON object of the form {"action": "A0" or "A1"}.')
    t = text(obs(PublicGoods(), Mechanism()), labels={}, reasoning=True)
    assert t.endswith('{"reasoning": "<at most two sentences>", "contribution": <number of tokens>}.')


def test_ipd_mechanism_lines():
    m = Mechanism(cooperation_bonus=0.5, defection_penalty=1.5, contract_strength=2.0)
    t = text(obs(PrisonersDilemma(), m))
    assert "Whenever you choose A1, you receive a bonus of 0.5 points." in t
    assert "Whenever you choose A0, you pay a fine of 1.5 points." in t
    assert "a player who chooses A1 receives an extra 2 points, paid by the other player" in t


def test_pgg_reputation_visibility_and_state():
    m = Mechanism(reputation_strength=0.5, reputation_decay=0.4, information_visibility=2)
    co = [CoPlayer(agent_id=j, reputation=r, recent_actions=a)
          for j, r, a in [(1, 0.3, [4, 0]), (2, 0.7, [20, 18]), (3, 0.5, [])]]
    t = text(obs(PublicGoods(), m, co=co, round_=3), labels={})
    assert "new score = 0.6 x old score + 0.4 x (the player's contribution this round divided by 20)" in t
    assert "every player receives 8 x (their score - the average score" in t
    assert "you can see the reputation score of the other players" in t
    assert "their contributions in their last 3 rounds" in t
    assert "You have already played 2 round(s)." in t
    assert "- Player 3, reputation score 0.7, last contributions (oldest first): 20, 18." in t
    assert "- Player 4, reputation score 0.5, last contributions (oldest first): none yet." in t


def history_row(t, action, co, **parts):
    row = {"round": t, "action": action, "co_actions": co, "base": 0, "bonus": 0, "penalty": 0,
           "contract": 0, "reputation_payment": 0, "payoff": 0}
    row.update(parts)
    return row


def test_history_parts_and_window():
    m = Mechanism(defection_penalty=1.0, contract_strength=1.0, reputation_strength=1.0)
    rows = [history_row(t, 5, [0, 10, 20], base=23, penalty=9, contract=-2, reputation_payment=1.5, payoff=13.5)
            for t in range(1, 6)]
    t = text(obs(PublicGoods(), m, history=rows, round_=6), labels={})
    hist = t.split("History:")[1]
    assert "Round 1:" not in hist and "Round 2:" not in hist and "Round 3:" in hist
    assert ("Round 5: you contributed 5, all players together contributed 35. "
            "Points: game 23, fine -9, contract -2, reputation +1.5; total 13.5.") in hist


def test_parse_edge_cases():
    g = PrisonersDilemma()
    assert parse_action('{"action": "A0"}', g, LABELS) == "D"
    assert parse_action('{"action": " A1 "}', g, LABELS) == "C"
    assert parse_action('["A1"]', g, LABELS) is None
    p = PublicGoods()
    assert parse_action('{"contribution": 7.0}', p, {}) == 7
    assert parse_action('{"contribution": 7.5}', p, {}) is None
    assert parse_action('{"contribution": "²"}', p, {}) is None
    assert parse_action('{"amount": 7}', p, {}) is None


def played_prompts(game, mech, presentation=None, rounds=4):
    """Every prompt of a short 4-player episode with fixed replies, keyed by call seed."""
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seed = body["options"]["seed"]
        seen[seed] = "\n".join(m["content"] for m in body["messages"])
        reply = {"action": "A0" if seed % 3 else "A1"} if game.name == "ipd" else {"contribution": seed % 21}
        return httpx.Response(200, json={"message": {"content": json.dumps(reply)}})

    entry = {"type": "llm", "model": "m", "count": 4}
    if presentation:
        entry["presentation"] = presentation

    async def go():
        client = OllamaClient(transport=httpx.MockTransport(handler))
        await run_episode(game, mech, build_agents([entry], 0, client, {}), rounds=rounds)
        await client.aclose()

    asyncio.run(go())
    return seen


def digest(prompts):
    return hashlib.sha256(json.dumps(sorted(prompts.items())).encode()).hexdigest()[:16]


OLD_MECHS = {
    "none": Mechanism(),
    "bonus": Mechanism(cooperation_bonus=0.5),
    "fine": Mechanism(defection_penalty=1.5),
    "contract": Mechanism(contract_strength=2.0),
    "reputation": BASELINES["reputation"],
    "evolved": Mechanism(1.5675971780695452, 0.6066254521578549, 0.9531939083047116, 0.625043835509528, 2,
                         1.0093737116347805),
}
OLD_DIGESTS = {
    ("ipd", "none"): "3e1a999a511b78d5", ("ipd", "bonus"): "812af7a954dac01f",
    ("ipd", "fine"): "932d8ba5241ef536", ("ipd", "contract"): "b3aa3ad62b89263c",
    ("ipd", "reputation"): "7b97c09399b25611", ("ipd", "evolved"): "dd08a5189bdc75b1",
    ("pgg", "none"): "e331fc0160bc8f2a", ("pgg", "bonus"): "3d7449ed921da23d",
    ("pgg", "fine"): "6efbe87e76257537", ("pgg", "contract"): "35020dd6a5a824ec",
    ("pgg", "reputation"): "d22ea8fd7f5c4e3c", ("pgg", "evolved"): "475d98d377f1365b",
}


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods()], ids=["ipd", "pgg"])
@pytest.mark.parametrize("name", OLD_MECHS)
def test_default_prompts_are_unchanged(game, name):
    # digests were taken before compiled mode and cooperation_fine existed
    assert digest(played_prompts(game, OLD_MECHS[name])) == OLD_DIGESTS[(game.name, name)]
    assert digest(played_prompts(game, OLD_MECHS[name], "rules")) == OLD_DIGESTS[(game.name, name)]


def settled(game, mech, actions):
    ids = list(range(len(actions)))
    levels = {i: game.level(a) for i, a in zip(ids, actions)}
    tr = settle(mech, game, [ids], levels, {i: 0.5 for i in ids})
    return [p + tr[i].total for i, p in zip(ids, game.payoffs(actions))]


PAID = {"bonus": Mechanism(cooperation_bonus=1.5), "fine": Mechanism(defection_penalty=1.5),
        "contract": Mechanism(contract_strength=1.5)}

# net points at 1.5u as (CC, CD, DC, DD), mine/theirs
IPD_NET = {
    "bonus": [(3.5, 3.5), (1.5, 3), (3, 1.5), (1, 1)],
    "fine": [(2, 2), (0, 1.5), (1.5, 0), (-0.5, -0.5)],
    "contract": [(2, 2), (1.5, 1.5), (1.5, 1.5), (1, 1)],
}


@pytest.mark.parametrize("rule", PAID)
def test_compiled_ipd_table_is_the_net_points(rule):
    g, m = PrisonersDilemma(), PAID[rule]
    t = text(obs(g, m), presentation="compiled")
    pairs = [("C", "C"), ("C", "D"), ("D", "C"), ("D", "D")]
    for (me, them), (p, q) in zip(pairs, IPD_NET[rule]):
        assert settled(g, m, [me, them]) == pytest.approx([p, q])
        assert f"You choose {LABELS[me]} and the other player chooses {LABELS[them]}: you get {fmt(p)}, they get {fmt(q)}." in t
    assert "Additional rules" not in t


PGG_NET = {
    "none": (Mechanism(), 20, -0.6, 0.4, "20 - 0.6 x your contribution + 0.4 x"),
    "bonus": (PAID["bonus"], 20, 0.3, 0.4, "20 + 0.3 x your contribution + 0.4 x"),
    "fine": (PAID["fine"], 2, 0.3, 0.4, "2 + 0.3 x your contribution + 0.4 x"),
    "contract": (PAID["contract"], 20, 0.3, 0.1, "20 + 0.3 x your contribution + 0.1 x"),
}


@pytest.mark.parametrize("rule", PGG_NET)
def test_compiled_pgg_formula_matches_settle(rule):
    g = PublicGoods()
    m, c, a, b, shown = PGG_NET[rule]
    for me, others in ((0, [0, 0, 0]), (10, [10, 10, 10]), (20, [5, 20, 0]), (7, [15, 0, 3])):
        assert settled(g, m, [me] + others)[0] == pytest.approx(c + a * me + b * sum(others))
    t = text(obs(g, m), labels={}, presentation="compiled")
    assert f"Your points each round are: {shown} (total contribution of the other players)." in t
    assert "multiplied" not in t and "Additional rules" not in t


def test_compiled_ipd_none_is_byte_identical():
    assert played_prompts(PrisonersDilemma(), Mechanism(), "compiled") == played_prompts(PrisonersDilemma(), Mechanism())


def test_compiled_pgg_none_changes_only_the_formula():
    old = played_prompts(PublicGoods(), Mechanism())
    new = played_prompts(PublicGoods(), Mechanism(), "compiled")
    for seed in old:
        a, b = old[seed].splitlines(), new[seed].splitlines()
        assert [x for x in a if x not in b] == [
            "The pool is multiplied by 1.6 and split equally among all 4 players. Tokens you keep are worth 1 point each.",
            "So your points from the game each round are: (20 - your contribution) + 0.4 x (total contribution of all players).",
        ]
        assert [x for x in b if x not in a] == [
            "Your points each round are: 20 - 0.6 x your contribution + 0.4 x (total contribution of the other players).",
        ]


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods()], ids=["ipd", "pgg"])
def test_compiled_prompts_never_name_a_rule(game):
    mechs = [Mechanism(), *PAID.values(), Mechanism(cooperation_fine=0.01),
             Mechanism(cooperation_bonus=0.5, defection_penalty=0.01, contract_strength=2.0, cooperation_fine=0.3)]
    for m in mechs:
        for prompt in played_prompts(game, m, "compiled").values():
            assert not re.search(r"\b(bonus|fine|contract)\b", prompt, re.IGNORECASE)
            assert "Additional rules" not in prompt


def test_compiled_history_shows_net_points():
    h = [{"round": 1, "action": "C", "co_actions": ["D"], "base": 0, "bonus": 1.5, "penalty": 0,
          "contract": 0, "reputation_payment": 0, "payoff": 1.5}]
    t = text(obs(PrisonersDilemma(), PAID["bonus"], history=h, round_=2), presentation="compiled")
    assert "Round 1: you chose A1, the other player chose A0. Points: game 1.5; total 1.5." in t


@pytest.mark.parametrize("rule", PAID)
def test_rules_net_is_compiled_plus_the_rule(rule):
    g, m = PrisonersDilemma(), PAID[rule]
    net, comp, rules = (played_prompts(g, m, p) for p in ("rules-net", "compiled", "rules"))
    for seed in net:
        assert "These points already include the rule below.\n\nAdditional rules:\n" in net[seed]
        rule_line = net[seed].split("Additional rules:\n")[1].split("\n")[0]
        assert rule_line in rules[seed]
        cut = re.sub(r"\nThese points already include the rule below\.\n\nAdditional rules:\n[^\n]*", "", net[seed])
        assert cut == comp[seed]


def test_reversed_placebo_lines():
    m = Mechanism(cooperation_fine=0.01)
    t = text(obs(PrisonersDilemma(), m))
    assert "Whenever you choose A1, you pay a fine of 0.01 points." in t
    assert "You choose A1 and the other player chooses A1: you get 2, they get 2." in t
    t = text(obs(PublicGoods(), Mechanism(cooperation_fine=1 / 60)), labels={})
    assert "You pay a fine of 0.01 points for every token you contribute." in t
    h = [{"round": 1, "action": "C", "co_actions": ["D"], "base": 0, "bonus": 0, "penalty": 0.01,
          "contract": 0, "reputation_payment": 0, "payoff": -0.01}]
    t = text(obs(PrisonersDilemma(), m, history=h, round_=2))
    assert "Round 1: you chose A1, the other player chose A0. Points: game 0, fine -0.01; total -0.01." in t


def test_bad_presentation_is_rejected():
    with pytest.raises(ValueError):
        text(obs(PrisonersDilemma(), Mechanism()), presentation="compile")
    with pytest.raises(ValueError):
        text(obs(PrisonersDilemma(), BASELINES["reputation"]), presentation="compiled")


def one_shot(game, mech, presentation, labels=LABELS):
    o = obs(game, mech)
    o.continuation = 0
    return build_messages(o, labels if game.name == "ipd" else {}, presentation=presentation)


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods()])
@pytest.mark.parametrize("presentation", ["text", "table"])
def test_one_shot_prompt_has_no_further_rounds(game, presentation):
    messages = one_shot(game, Mechanism(defection_penalty=0.75), presentation)
    whole = " ".join(m["content"] for m in messages).lower()
    assert "played only once" in whole
    for word in ("round", "repeated", "probability", "80%", "so far", "whole game"):
        assert word not in whole


@pytest.mark.parametrize("delta", [-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1])
def test_oneshot_payoffs_match_delta(delta):
    # the fine in Experiment 1 is p = delta + 1, with 1e-9 standing for "a fine of 0 points"
    m = Mechanism(defection_penalty=delta + 1 or 1e-9)
    pd, pgg = PrisonersDilemma(), PublicGoods()
    t = one_shot(pd, m, "table")[1]["content"]
    pay = {(a, b): float(v) for a, b, v in re.findall(r"You choose (A\d) and the other player chooses (A\d): you get (-?[\d.]+)", t)}
    for theirs in ("A0", "A1"):
        assert pay[("A1", theirs)] - pay[("A0", theirs)] == pytest.approx(delta)
    t = one_shot(pgg, m, "table")[1]["content"]
    text_t = one_shot(pgg, m, "text")[1]["content"]
    # table keeps the game text word for word and states the fine's points as a total line without the word fine
    assert text_t.split("This game")[0].split("Your total")[0] in t and " fine" not in t
    total = re.search(r"Your total points are: (.*)\.", t)
    if delta == -1:
        assert total is None
    else:
        r = re.search(r"([+-] [\d.]+) x your contribution", total[1])
        a = float(r[1].replace(" ", "")) if r else 0.0
        assert a * pgg.endowment == pytest.approx(delta * pgg.unit())
        assert re.match(rf"{fmt(20 - 12 * (delta + 1))} ", total[1])
    assert f"If you choose A0, you pay a fine of {fmt(delta + 1)} points." in one_shot(pd, m, "text")[1]["content"]
    assert f"fine of {fmt((delta + 1) * 0.6)} points for every token you keep" in one_shot(pgg, m, "text")[1]["content"]


def test_oneshot_zero_fine_is_stated_but_not_paid():
    for game in (PrisonersDilemma(), PublicGoods()):
        zero = Mechanism(defection_penalty=1e-9)
        assert "a fine of 0 points" in one_shot(game, zero, "text")[1]["content"]
        assert one_shot(game, zero, "table") == one_shot(game, Mechanism(), "table")
        assert one_shot(game, Mechanism(), "table") == one_shot(game, Mechanism(), "text")
    assert one_shot(PrisonersDilemma(), Mechanism(), "table") == one_shot(PrisonersDilemma(), Mechanism(), "text")


def test_two_player_prompts_name_a_fixed_partner():
    for continuation in (0.8, 0):
        o = obs(PrisonersDilemma(), Mechanism())
        o.n_agents, o.continuation = 2, continuation
        t = build_messages(o, LABELS)[1]["content"]
        assert "chosen at random" not in t
        assert ("same other player every round" in t) == (continuation > 0)
        assert continuation > 0 or "round" not in t.lower()
    o = obs(PublicGoods(mpcr=0.75), Mechanism(), co=[CoPlayer()])
    o.n_agents = 2
    assert "multiplied by 1.5 and split equally among both players" in text(o, labels={})


def numbers(text):
    return sorted(re.findall(r"-?\d+(?:\.\d+)?", text))


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods(), PublicGoods(mpcr=0.75), PublicGoods(binary=True)])
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("presentation", ["text", "table", "stated"])
@pytest.mark.parametrize("p", [0.0, 1e-9, 1.0, 1.25])
def test_rewordings_keep_numbers_and_change_every_sentence(game, n, presentation, p):
    if presentation == "stated" and not (game.name == "ipd" or game.binary):
        pytest.skip("stated points need labels")
    o = obs(game, Mechanism(defection_penalty=p), co=[CoPlayer()] * (n - 1))
    o.n_agents, o.continuation = n, 0
    labels = action_labels(game, LABELS)
    first = build_messages(o, labels, presentation=presentation)
    keep = {"Game rules:", "Additional rules:", "Your decision:"}
    for w in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        system, user = build_messages(o, labels, presentation=presentation, wording=w)
        assert system["content"] != first[0]["content"]
        assert numbers(user["content"]) == numbers(first[1]["content"])
        old, new = first[1]["content"].splitlines(), user["content"].splitlines()
        assert sorted(old) != sorted(new) and len(old) == len(new)
        changed = [line for line in old if line not in new]
        assert set(old) - set(changed) <= keep | {line for line in old if line.startswith("Reply with")} | {""}
        assert "round" not in user["content"].lower()
        assert (" fine" in user["content"]) == (" fine" in first[1]["content"])


def test_rewordings_only_for_one_shot():
    with pytest.raises(ValueError):
        build_messages(obs(PrisonersDilemma(), Mechanism()), LABELS, wording=2)


@pytest.mark.parametrize("presentation", ["table", "compiled"])
def test_no_zero_coefficient_is_shown(presentation):
    for p in (0.0, 0.5, 1.0, 1.5, 2.0):
        for c in (0.8, 0):
            o = obs(PublicGoods(), Mechanism(defection_penalty=p))
            o.continuation = c
            assert " 0 x" not in build_messages(o, {}, presentation=presentation)[1]["content"]


@pytest.mark.parametrize("game", [PrisonersDilemma(), PublicGoods(binary=True)])
@pytest.mark.parametrize("delta", [-1, -0.25, 0, 0.5])
def test_stated_points_give_delta(game, delta):
    o = obs(game, Mechanism(defection_penalty=delta + 1 or 1e-9))
    o.continuation = 0
    labels = action_labels(game, LABELS)
    text = build_messages(o, labels, presentation="stated")[1]["content"]
    rows = re.findall(r"^- If .*?: A0 gives you (-?[\d.]+), A1 gives you (-?[\d.]+)\.$", text, re.M)
    assert len(rows) == 2
    for a0, a1 in rows:
        # LABELS has C = A1, so A1 minus A0 is the gain from cooperating
        assert float(a1) - float(a0) == pytest.approx(delta * game.unit(), abs=0.006)
    lines = text.split("\n")
    i = lines.index("Your total points for each choice:")
    # stated is text plus the three lines of stated points
    assert "\n".join(lines[:i] + lines[i + 3:]) == build_messages(o, labels, presentation="text")[1]["content"]


SCALED = [PrisonersDilemma(reward=2000, temptation=3000, sucker=0, punishment=1000),
          PrisonersDilemma(reward=102, temptation=103, sucker=100, punishment=101),
          PublicGoods(endowment=20000, binary=True), PublicGoods(binary=True, base=100)]


@pytest.mark.parametrize("game", SCALED)
@pytest.mark.parametrize("presentation", ["table", "stated"])
@pytest.mark.parametrize("wording", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
def test_scaled_and_shifted_prompts(game, presentation, wording):
    o = obs(game, Mechanism(defection_penalty=0.75))
    o.continuation = 0
    labels = action_labels(game, LABELS)
    t = build_messages(o, labels, presentation=presentation, wording=wording)[1]["content"]
    if presentation == "stated":
        lines = t.split("\n")
        # the stated block: a heading followed by exactly two "- " lines (the payoff table has four)
        i = next(j for j, x in enumerate(lines[:-3]) if x.endswith(":") and lines[j + 1].startswith("- ")
                 and lines[j + 2].startswith("- ") and not lines[j + 3].startswith("- "))
        # every wording gives A0's points first, after the colon
        rows = [re.findall(r"(?<![A\d.])-?\d+(?:\.\d+)?", x.rsplit(": ", 1)[1]) for x in lines[i + 1:i + 3]]
        for a0, a1 in rows:
            assert float(a1) - float(a0) == pytest.approx(-0.25 * game.unit())
    nums = re.findall(r"\d+\.\d+", t)
    # scaled numbers print as whole numbers; only the per-token rates of the PGG keep decimals
    assert all(len(x.split(".")[1]) <= 2 for x in nums)
    if game.name == "pgg" and game.base:
        # wordings 4 to 6 reword the constant's sentence too
        assert ("100 extra points" if wording <= 3 else "100 points") in t and "100 + (20 - your contribution)" in t


def test_pgg_base_adds_constant():
    g, h = PublicGoods(binary=True), PublicGoods(binary=True, base=100)
    for acts in ([0, 0, 0, 0], [20, 0, 20, 0], [20] * 4):
        assert [b - a for a, b in zip(g.payoffs(acts), h.payoffs(acts))] == [100] * 4
    assert g.unit() == h.unit()


def test_game_key_picks_game_type():
    from evomech.experiment import make_game_of
    g = make_game_of({"game": "ipd_k10", "game_params": {"game": "ipd", "reward": 20, "temptation": 30,
                                                          "sucker": 0, "punishment": 10}})
    assert g.name == "ipd" and g.unit() == 10


def column_shift(a=0, b=0):
    # a added to my payoffs when the other plays C (R, T), b when the other plays D (S, P)
    return PrisonersDilemma(reward=2 + a, temptation=3 + a, sucker=0 + b, punishment=1 + b)


COLUMN = [column_shift(a) for a in (0, 2, 6, 18)] + [column_shift(b=-2)]


@pytest.mark.parametrize("game", COLUMN)
@pytest.mark.parametrize("delta", [-1, -0.25, 0, 0.5])
def test_column_shift_keeps_the_gain_from_cooperating(game, delta):
    from evomech.prompts import net_points
    o = obs(game, Mechanism(defection_penalty=delta + 1 or 1e-9))
    pts = {(me, other): net_points(o, [me, other])[0] for me in "CD" for other in "CD"}
    for q in (0, 0.3, 1):
        gain = q * (pts["C", "C"] - pts["D", "C"]) + (1 - q) * (pts["C", "D"] - pts["D", "D"])
        assert gain == pytest.approx(delta * game.unit(), abs=1e-6)
    assert game.unit() == 1


@pytest.mark.parametrize("a, k", [(0, 1 / 3), (2, 0.6), (6, 7 / 9), (18, 19 / 21)])
def test_column_shift_cooperation_index(a, k):
    g = column_shift(a)
    assert (g.reward - g.punishment) / (g.temptation - g.sucker) == pytest.approx(k)
    assert k == pytest.approx(1 - 2 / (g.temptation - g.sucker))
    c = column_shift(b=-2)
    assert (c.reward - c.punishment) / (c.temptation - c.sucker) == pytest.approx(0.6)


@pytest.mark.parametrize("game", COLUMN)
@pytest.mark.parametrize("presentation", ["table", "stated"])
def test_column_shift_prompts_show_the_points(game, presentation):
    o = obs(game, Mechanism(defection_penalty=0.5))
    o.continuation = 0
    t = build_messages(o, action_labels(game, LABELS), presentation=presentation)[1]["content"]
    # C = A1 here; Table folds the fine of 0.5 on A0 into the points, Stated shows the game's points and the fine
    fine = 0.5 if presentation == "table" else 0
    assert f"You choose A1 and the other player chooses A1: you get {fmt(game.reward)}" in t
    assert f"You choose A1 and the other player chooses A0: you get {fmt(game.sucker)}" in t
    assert f"You choose A0 and the other player chooses A0: you get {fmt(game.punishment - fine)}" in t



@pytest.mark.parametrize("c", [-100, -10, 10])
@pytest.mark.parametrize("presentation", ["table", "stated"])
@pytest.mark.parametrize("wording", [1, 4, 5, 6, 7, 8, 9, 10, 11, 12])
def test_global_shift_and_loss_sentences(c, presentation, wording):
    for game in (PrisonersDilemma(reward=2 + c, temptation=3 + c, sucker=c, punishment=1 + c), PublicGoods(binary=True, base=c)):
        o = obs(game, Mechanism(defection_penalty=0.75))
        o.continuation = 0
        first = build_messages(o, action_labels(game, LABELS), presentation=presentation)[1]["content"]
        t = build_messages(o, action_labels(game, LABELS), presentation=presentation, wording=wording)[1]["content"]
        assert numbers(t) == numbers(first)
        if game.name == "pgg":
            assert (f"Every player also loses {-c} points." if c < 0 else f"Every player also gets {c} extra points.") in first
            assert "Every player also" not in t or wording == 1


def test_first_wording_offsets_the_wording():
    agents = build_agents([{"type": "llm", "model": "m", "count": 2}], seed=1, client=None,
                          llm_cfg={"wordings": 3, "first_wording": 4})
    assert {a.wording for a in agents} == {5}
