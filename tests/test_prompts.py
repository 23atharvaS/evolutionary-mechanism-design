from evomech.agents import CoPlayer, Observation
from evomech.games import PrisonersDilemma, PublicGoods
from evomech.mechanism import Mechanism
from evomech.prompts import build_messages, parse_action, response_schema

LABELS = {"C": "A1", "D": "A0"}


def obs(game, mech, history=(), co=None, round_=1):
    if co is None:
        co = [CoPlayer()] * (1 if game.name == "ipd" else 3)
    return Observation(
        agent_id=0, round=round_, game=game, mechanism=mech, n_agents=4, continuation=0.8,
        history_window=3, history=list(history), total_payoff=0.0, reputation=0.5, co_players=co,
    )


def text(o, labels=LABELS, reasoning=False):
    return build_messages(o, labels, reasoning)[1]["content"]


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
