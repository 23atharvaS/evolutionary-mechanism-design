"""Does label-balanced sampling remove a label preference? Uses existing data only, no model calls.

    python scripts/analyze_label_artifact.py   -> results/label_artifact/*, docs/figures/label_artifact.png

With C shown as A1 in half the decisions and as A0 in the other half, the expected sampled
cooperation rate is S(x, b) = 0.5 * (sigmoid(x + b) + sigmoid(x - b)), where x is the debiased
C-logit and b the label bias (Experiment 3 read-out). The script
0. checks that the sampled runs and the read-out runs sent the same messages and JSON schema: every
   request is rebuilt with a stand-in client (no model), its cache key must be in the run's cache,
   and the messages of matching cells are compared,
1. compares S and sigmoid(x) with the sampled rates of Experiments 1 and 2 in the same PD cells,
2. compares incentive effects, lambda and reciprocity measured three ways: sampled, S (what a
   balanced sampled study would see in expectation) and debiased,
3. lists hypotheses whose verdict or sign differs between the two read-outs,
4. reports b per model and game with bootstrap CIs,
5. draws S(x, b) against x with the observed cells on top.
"""

import asyncio
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_experiments as ae  # noqa: E402
import analyze_readout as ar  # noqa: E402
from evomech.experiment import build_agents, episode_grid, load_config, make_game_of  # noqa: E402
from evomech.llm import Reply  # noqa: E402
from evomech.mechanism import resolve  # noqa: E402
from evomech.simulation import run_episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT, FIGS = ROOT / "results" / "label_artifact", ROOT / "docs" / "figures"
B = 2000
# top-p of the sampler in Experiments 1 and 2: Ollama's default for the two 3B models,
# the qwen3:4b-instruct Modelfile params (top_p 0.8) for Qwen3-4B
TOP_P = {"Llama-3.2-3B": 0.9, "Qwen2.5-Coder-3B": 0.9, "Qwen3-4B": 0.8}
ORDER = ["Llama-3.2-3B", "Llama-3.1-8B", "Qwen2.5-Coder-3B", "Qwen3-4B", "Qwen3-8B"]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def s_balanced(x, b):
    """Expected sampled P(C) when half the decisions see C as A1 (logit x + b) and half as A0 (x - b)."""
    return 0.5 * (sigmoid(x + b) + sigmoid(x - b))


def slope_balanced(x, b):
    """dS/dx: how fast the balanced sampled rate moves with the payoff-driven logit."""
    return 0.5 * (sigmoid(x + b) * (1 - sigmoid(x + b)) + sigmoid(x - b) * (1 - sigmoid(x - b)))


def truncate(q, top_p):
    # top-p keeps only the leading label once its share reaches top_p (two labels, other tokens ignored)
    q = np.asarray(q, float)
    return np.where(q >= top_p, 1.0, np.where(q <= 1 - top_p, 0.0, q))


def fit_stats(obs, pred):
    """Pearson r, mean absolute error and calibration slope (OLS of observed on predicted)."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    r = np.corrcoef(obs, pred)[0, 1] if pred.std() > 0 and obs.std() > 0 else np.nan
    slope = np.polyfit(pred, obs, 1)[0] if pred.std() > 0 else np.nan
    return {"r": r, "mae": np.abs(obs - pred).mean(), "slope": slope}


def effect(table, col, hi=1.0, lo=-1.0):
    """Mean of col at delta = hi minus delta = lo (the incentive effect)."""
    return table.loc[table.delta == hi, col].mean() - table.loc[table.delta == lo, col].mean()


def boot_mean(x, b=B, seed=0):
    x = np.asarray(x, float)
    draws = x[np.random.default_rng(seed).integers(0, len(x), (b, len(x)))].mean(axis=1)
    return x.mean(), *np.percentile(draws, [2.5, 97.5]), draws


# ---------- 0. same prompts ----------

class Stand:
    """Records every request with the cache key OllamaClient.chat would use; answers a random allowed label."""

    def __init__(self, num_ctx):
        self.sent, self.num_ctx = [], num_ctx

    async def chat(self, model, messages, schema, temperature, seed, max_tokens, logprobs=0, think=False):
        options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        extra = {k: v for k, v in (("logprobs", logprobs), ("think", think)) if v}
        key = hashlib.sha256(json.dumps([model, messages, schema, options] + ([extra] if extra else []),
                                        sort_keys=True).encode()).hexdigest()
        self.sent.append((key, model, json.dumps([messages, schema], sort_keys=True)))
        field = schema["required"][-1]
        return Reply(json.dumps({field: schema["properties"][field]["enum"][seed % 2]}), 0.0, True)


def requests(name, seeds):
    """Round-1 PD requests of a config: (number found in its cache, number sent, {cell: set of messages})."""
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    db = sqlite3.connect(ROOT / cfg["llm"]["cache"])
    cells, hits, total = {}, 0, 0
    for job in episode_grid(cfg):
        if job["seed"] not in seeds or job["game"] != "ipd":
            continue
        stand = Stand(cfg["llm"].get("num_ctx", 4096))
        agents = build_agents(job["population_spec"], job["seed"], stand, cfg["llm"])
        asyncio.run(run_episode(make_game_of(job), resolve(job["mechanism_spec"]), agents, rounds=1,
                                continuation=cfg["continuation"], seed=job["seed"], history_window=cfg["history_window"]))
        frame = job["population"].split("_")[1] if "_" in job["population"] else ""
        for key, model, text in stand.sent:
            total += 1
            hits += db.execute("SELECT 1 FROM replies WHERE key = ?", (key,)).fetchone() is not None
            cells.setdefault((model, job["mechanism"], frame, job["seed"] % 3), set()).add(text)
    db.close()
    return hits, total, cells


def prompt_check(lines):
    lines.append("0. Same prompts in the sampled and the read-out runs (round 1, PD; cache keys rebuilt, no model)")
    for sampled, readout, seeds in (("oneshot_pd", "readout_oneshot", range(6)),
                                    ("pairs_pd_oneshot", "readout_pairs_oneshot", range(6)),
                                    ("pairs_pd_repeated", "readout_pairs_repeated", range(6))):
        hs, ts, a = requests(sampled, seeds)
        hr, tr, b = requests(readout, seeds)
        same = sum(a[k] == b[k] for k in a if k in b)
        lines.append(f"   {sampled}: {hs} of {ts} requests in its cache; {readout}: {hr} of {tr}; "
                     f"cells with identical messages and schema: {same} of {sum(k in b for k in a)}")


# ---------- data ----------

def reads(d):
    """Per read-out decision: C probability under each mapping, x, b, S and sigmoid(x)."""
    d = d.copy()
    d["qA0"], d["qA1"] = sigmoid(d.c_logit_A0), sigmoid(d.c_logit_A1)
    d["x"], d["b"] = (d.c_logit_A0 + d.c_logit_A1) / 2, (d.c_logit_A1 - d.c_logit_A0) / 2
    d["S"], d["sx"] = (d.qA0 + d.qA1) / 2, d.p_c
    d["own"] = np.where(d.coop_label == "A1", d.qA1, d.qA0)
    return d


KEY = ["model", "mechanism", "delta", "frame", "wording"]
READ_COLS = {"qA0": "mean", "qA1": "mean", "S": "mean", "sx": "mean", "x": "mean", "b": "mean"}


def readout_cells():
    one = reads(pd.concat([ar.load("oneshot"), ar.load("oneshot_8b")]))
    one = one[one.game == "ipd"].assign(frame=lambda d: d.population.str.split("_").str[1])
    one["delta"] = [np.nan if m == "no_fine" else float(m.split("_")[1]) for m in one.mechanism]
    pairs = reads(ar.load("pairs_oneshot"))
    pairs = pairs[pairs.game == "ipd"].assign(frame="two-player one-shot", delta=np.nan)
    rep = reads(ar.load("pairs_repeated"))
    selfp = rep.population.str.split("+").str[0] == rep.population.str.split("+").str[1]
    rep = rep[(rep.game == "ipd") & (rep["round"] == 1) & selfp].assign(frame="two-player round 1", delta=np.nan)
    cells = pd.concat([one, pairs, rep]).groupby(KEY, dropna=False).agg(READ_COLS).reset_index()
    return cells


def sampled_cells():
    s1 = ae.oneshot_data("pd")
    pairs = ae.pairs_data()
    two = []
    for horizon, frame in (("oneshot", "two-player one-shot"), ("repeated", "two-player round 1")):
        d = pairs[("pd", horizon)]
        two.append(d[d.self & (d["round"] == 1)].assign(frame=frame, delta=np.nan))
    s = pd.concat([s1, *two])
    g = s.groupby(KEY + ["coop_label"], dropna=False)["level"].agg(["mean", "size"]).unstack("coop_label")
    g.columns = [f"obs_{label}" if stat == "mean" else f"n_{label}" for stat, label in g.columns]
    g = g.reset_index()
    g["obs"] = (g.obs_A0 + g.obs_A1) / 2
    return g


def matched():
    m = sampled_cells().merge(readout_cells(), on=KEY, how="inner")
    # Table at delta -1 and Table no fine are the Text no-fine prompt with the same seeds
    # (results/oneshot/analysis.txt, cache replays), so they are copies, not new cells
    m["dup"] = (m.frame == "table") & m.mechanism.isin(["no_fine", "delta_-1"])
    # binomial noise alone, if S were exactly right (normal approximation)
    var = 0.25 * (m.qA0 * (1 - m.qA0) / m.n_A0 + m.qA1 * (1 - m.qA1) / m.n_A1)
    m["noise_mae"] = np.sqrt(2 / np.pi * var)
    tp = m.model.map(TOP_P)
    m["S_top_p"] = (truncate(m.qA0, tp) + truncate(m.qA1, tp)) / 2
    return m


# ---------- 1. prediction ----------

def prediction(m, lines):
    m = m[~m.dup]
    rows = []
    for model, g in [*m.groupby("model"), ("all", m)]:
        row = {"model": model, "cells": len(g), "mean_abs_b": g.b.abs().mean(), "noise_mae": g.noise_mae.mean()}
        for name, col in (("S", "S"), ("sigmoid_x", "sx"), ("S_top_p", "S_top_p")):
            row.update({f"{k}_{name}": v for k, v in fit_stats(g.obs, g[col]).items()})
        per_map = fit_stats(np.r_[g.obs_A0, g.obs_A1], np.r_[g.qA0, g.qA1])
        row.update({f"{k}_per_mapping": v for k, v in per_map.items()})
        rows.append(row)
    t = pd.DataFrame(rows)
    lines.append("1. Prediction of the sampled PD rates (Experiments 1 and 2) from the Experiment 3 read-out")
    lines.append(f"   matched cells: {len(m)} (copies dropped); per model: {m.groupby('model').size().to_dict()}")
    lines.append(t.round(3).to_string(index=False))
    two = m[m.frame.str.startswith("two")].groupby(["model", "frame"])[["obs", "S", "sx", "b"]].mean()
    lines.append("\n   Two-player cells (mean over wordings): observed sampled rate, S, sigmoid(x), b")
    lines.append(two.round(3).to_string())
    return t, two


# ---------- 2. attenuation ----------

def incentive(m, rc, lines):
    rows = []
    fits = pd.read_csv(ROOT / "results" / "readout" / "fits.csv")
    sampled_fits = pd.read_csv(ROOT / "results" / "oneshot" / "fits.csv")
    d1 = ae.oneshot_data("pd")
    one = reads(pd.concat([ar.load("oneshot"), ar.load("oneshot_8b")]))
    for model in ORDER:
        r = rc[(rc.model == model) & rc.frame.isin(["text", "table"])]
        row = {"model": model, "mean_b": r.b.mean(), "mean_abs_b": r.b.abs().mean(),
               "effect_debiased": effect(r, "sx"), "effect_S": effect(r, "S")}
        # lambda from the same fractional logit as analyze_readout, on sigmoid(x) and on S
        d = one[(one.model == model) & (one.game == "ipd")]
        row["lambda_debiased"] = ar.qre(ar.points(d), True)["lambda"]
        row["lambda_S"] = ar.qre(ar.points(d.assign(p_c=d.S)), True)["lambda"]
        cond = "plain" if model in TOP_P else "8B"
        reported = fits[(fits.condition == cond) & (fits.game == "ipd") & (fits.model == model)]["lambda"].iloc[0]
        assert abs(reported - row["lambda_debiased"]) < 1e-6, (model, reported, row["lambda_debiased"])
        if model in TOP_P:
            s = m[(m.model == model) & m.frame.isin(["text", "table"])]
            hi, lo = d1[(d1.model == model) & (d1.delta == 1)].level, d1[(d1.model == model) & (d1.delta == -1)].level
            se = np.sqrt(hi.var() / len(hi) + lo.var() / len(lo))
            row.update({"effect_sampled": effect(s, "obs"), "effect_sampled_lo": effect(s, "obs") - 1.96 * se,
                        "effect_sampled_hi": effect(s, "obs") + 1.96 * se})
            sweep = d1[(d1.model == model) & d1.delta.notna()]
            row["lambda_sampled_label_term"] = sampled_fits[(sampled_fits.game == "pd") &
                                                            (sampled_fits.model == model)]["lambda"].iloc[0]
            # the plain analysis: same fit with the label term set to zero
            row["lambda_sampled_no_label_term"] = ae.qre(ae.grouped(sweep.assign(s=0.0)), "pd", frame=True)["lambda"]
        rows.append(row)
    t = pd.DataFrame(rows)
    t["ratio_effect_sampled"] = t.effect_sampled / t.effect_debiased
    t["ratio_effect_S"] = t.effect_S / t.effect_debiased
    t["ratio_lambda_S"] = t.lambda_S / t.lambda_debiased
    t["ratio_lambda_sampled_label_term"] = t.lambda_sampled_label_term / t.lambda_debiased
    t["ratio_lambda_sampled_no_label_term"] = t.lambda_sampled_no_label_term / t.lambda_debiased
    lines.append("\n2a. Incentive effect P(C | delta +1) - P(C | delta -1) and lambda (PD, Text and Table pooled)")
    lines.append(t.round(3).to_string(index=False))
    return t


def reciprocity(lines):
    rep = reads(pd.concat([ar.load("pairs_repeated"), ar.load("pairs_repeated_8b")]))
    rep = rep[rep.game == "ipd"]
    sampled_h7 = pd.read_csv(ROOT / "results" / "pairs" / "hypotheses.csv").query("hyp == 'H7' and game == 'pd'")
    # Experiment 3 games are played with the sampled answer (temperature 1) of the agent's own mapping, and the
    # read-out of that mapping comes from the same request: a direct check of the read-out against sampling
    bins = pd.cut(rep.own, [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1], include_lowest=True)
    cal = rep.groupby(bins, observed=True).agg(decisions=("own", "size"), read_out=("own", "mean"),
                                               sampled=("level", "mean"))
    lines.append("\n2b. Repeated PD, Experiment 3: sampled share of C against the read-out of the same request")
    lines.append(cal.round(3).to_string())
    rows = []
    for name, col in (("debiased", "p_c"), ("S", "own"), ("sampled", "level")):
        # own = P(C) under the agent's own label mapping: what a sampled agent would play, in expectation
        h = ar.histories(rep.assign(p_c=rep[col]))
        h = h[h.after_c.notna() & h.after_d.notna()]
        for pop, g in h.groupby("population"):
            diff = g.after_c - g.after_d
            k, n, p = ae.sign_test(diff.tolist())
            rows.append({"pairing": pop, "measure": name, "recip": diff.mean(), "positive": k, "agents": n, "p_sign": p})
    t = pd.DataFrame(rows).pivot(index="pairing", columns="measure")
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t["mean_abs_b"] = rep.assign(ab=rep.b.abs()).groupby("population").ab.mean()
    t["recip_sampled_exp2"] = sampled_h7.set_index("unit").estimate
    t["ratio_S"] = t.recip_S / t.recip_debiased
    t["ratio_sampled"] = t.recip_sampled / t.recip_debiased
    t["ratio_sampled_exp2"] = t.recip_sampled_exp2 / t.recip_debiased
    t = t.reset_index()
    lines.append("\n2c. Reciprocity in the repeated PD: mean over agents of P(C | partner C) - P(C | partner D).")
    lines.append("    debiased, S and sampled (the played actions) on the same Experiment 3 histories; "
                 "recip_sampled_exp2 = Experiment 2 H7 estimate (its own histories)")
    lines.append(t.round(3).to_string(index=False))
    return t


# ---------- 3. verdict flips ----------

def flips(lines):
    old = pd.concat([pd.read_csv(ROOT / "results" / "oneshot" / "hypotheses.csv"),
                     pd.read_csv(ROOT / "results" / "pairs" / "hypotheses.csv")])
    old = old[old.hyp.str.match(r"H[1-8]$")].assign(game=lambda d: d.game.replace({"pd": "ipd"}))
    new = pd.read_csv(ROOT / "results" / "readout" / "hypotheses.csv").query("condition == 'plain'")
    j = old.merge(new, on=["hyp", "game", "unit"], how="left", suffixes=("_sampled", "_debiased"))
    j["retested"] = j.verdict_debiased.notna()
    j["verdict_flip"] = j.retested & (j.verdict_sampled != j.verdict_debiased)
    j["sign_flip"] = np.sign(j.estimate_sampled) * np.sign(j.estimate_debiased) < 0  # an estimate of exactly 0 is no flip
    j["same_game"] = j.game == "ipd"  # the Experiment 3 PGG is binary, Experiments 1 and 2 used 0-20 tokens
    cols = ["hyp", "game", "unit", "estimate_sampled", "verdict_sampled", "estimate_debiased", "verdict_debiased",
            "retested", "verdict_flip", "sign_flip", "same_game"]
    j = j[cols]
    f = j[j.verdict_flip | j.sign_flip]
    lines.append(f"\n3. Hypotheses on both read-outs: {int(j.retested.sum())} of {len(j)} sampled tests retested "
                 f"(H5 has no read-out test); {int(j.verdict_flip.sum())} verdict flips, {int(j.sign_flip.sum())} sign "
                 f"flips; in the PD: {int((j.verdict_flip & j.same_game).sum())} verdict and "
                 f"{int((j.sign_flip & j.same_game).sum())} sign flips")
    lines.append(f.round(3).to_string(index=False))
    return j


# ---------- 4. label bias by size ----------

def label_bias(lines):
    one = reads(pd.concat([ar.load("oneshot"), ar.load("oneshot_8b")]))
    one["frame"] = one.population.str.split("_").str[1]
    pts = one.groupby(["game", "model", "mechanism", "frame", "wording"]).b.mean().reset_index()
    pts["unit"] = "prompt"
    rep = reads(pd.concat([ar.load("pairs_repeated"), ar.load("pairs_repeated_8b")]))
    selfp = rep.population.str.split("+").str[0] == rep.population.str.split("+").str[1]
    # repeated PD: one value per self-play seed (episode), so the bootstrap is over seeds
    rp = rep[selfp & (rep.game == "ipd")].assign(ab=lambda d: d.b.abs()).groupby(["model", "seed"]).agg(
        b=("b", "mean"), ab=("ab", "mean")).reset_index().assign(game="repeated PD")
    rows, draws = [], {}
    for (game, model), g in [*pts.groupby(["game", "model"]), *rp.groupby(["game", "model"])]:
        ab = g.ab if "ab" in g and g.ab.notna().all() else g.b.abs()
        mb, mlo, mhi, _ = boot_mean(g.b)
        a, alo, ahi, da = boot_mean(ab, seed=1)
        draws[(game, model)] = da
        rows.append({"game": {"ipd": "one-shot PD", "pgg": "one-shot binary PGG"}.get(game, game), "model": model,
                     "points": len(g), "mean_b": mb, "b_lo": mlo, "b_hi": mhi, "mean_abs_b": a, "abs_lo": alo,
                     "abs_hi": ahi})
    t = pd.DataFrame(rows)
    fam = []
    for game in ("ipd", "pgg", "repeated PD"):
        for small, big in (("Llama-3.2-3B", "Llama-3.1-8B"), ("Qwen3-4B", "Qwen3-8B")):
            d = draws[(game, big)] - draws[(game, small)]
            fam.append({"game": game, "small": small, "big": big,
                        "abs_b_big_minus_small": d.mean(), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    fam = pd.DataFrame(fam)
    lines.append("\n4. Label bias b (logits; positive prefers A1) and |b|, bootstrap 95% CIs over prompts "
                 "(one-shot) or self-play seeds (repeated)")
    lines.append(t.round(2).to_string(index=False))
    lines.append("\n   Within family, mean |b| of the 8B model minus the smaller model (bootstrap 95% CI)")
    lines.append(fam.round(2).to_string(index=False))
    return t, fam


# ---------- 5. figure ----------

def figure(m, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.linspace(-10, 10, 400)
    for b, ls in zip((0, 1, 2.5, 5, 15), ("-", "--", "-.", ":", (0, (8, 2, 1, 2, 1, 2)))):
        ax.plot(x, s_balanced(x, b), color="black", ls=ls, lw=1.2, label=f"b = {b:g}")
    m = m[~m.dup]
    for model, marker in (("Llama-3.2-3B", "o"), ("Qwen2.5-Coder-3B", "s"), ("Qwen3-4B", "^")):
        g = m[m.model == model]
        ax.scatter(g.x.clip(-10, 10), g.obs, marker=marker, s=18, facecolors="none", edgecolors="0.35",
                   label=f"{model} (sampled)")
    ax.set_xlabel("debiased C-logit x (clipped to ±10)")
    ax.set_ylabel("cooperation rate with balanced labels")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    prompt_check(lines)
    m = matched()
    pred, two = prediction(m, lines)
    inc = incentive(m, readout_cells(), lines)
    rec = reciprocity(lines)
    fl = flips(lines)
    lb, fam = label_bias(lines)
    figure(m, FIGS / "label_artifact.png")
    m.to_csv(OUT / "cells.csv", index=False)
    pred.to_csv(OUT / "prediction.csv", index=False)
    two.reset_index().to_csv(OUT / "two_player.csv", index=False)
    inc.to_csv(OUT / "incentive.csv", index=False)
    rec.to_csv(OUT / "reciprocity.csv", index=False)
    fl.to_csv(OUT / "flips.csv", index=False)
    lb.to_csv(OUT / "label_bias.csv", index=False)
    fam.to_csv(OUT / "label_bias_family.csv", index=False)
    text = "\n".join(lines)
    (OUT / "analysis.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
