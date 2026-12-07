"""Usage: python demo/export_demo.py [results_dir] [output data.js]

Exports real CleanPolicy episodes (trained DQN, hand pipeline, every human move sequence up to depth 4)
for the CleanPolicy Arena demo page. Everything comes from the saved model and the real test tables."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cleanpolicy import actions as A  # noqa: E402
from cleanpolicy.agents.dqn import DQNAgent  # noqa: E402
from cleanpolicy.baselines import FIXED_PIPELINE  # noqa: E402
from cleanpolicy.config import preset  # noqa: E402
from cleanpolicy.env import OBS_NAMES  # noqa: E402
from cleanpolicy.evaluator import TOL_SD, evaluate  # noqa: E402
from cleanpolicy.experiments import setup  # noqa: E402
from cleanpolicy.quality.dimensions import dq_dimensions  # noqa: E402

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.js")
cfg = preset("full", dataset="bc", data_dir="data", out_dir=RESULTS)
S = setup(cfg)
agent = DQNAgent.load(os.path.join(RESULTS, "bc", "models", "dqn__main__seed0.npz"))
SCH = S.schema
NUM = SCH.numeric
SEV, SEED = 0.15, 4242
HERO = "mixed_spike_missing"
OTHERS = ["missing", "noise", "duplicates", "mixed_dup_noise", "unseen_mix"]
MAX_DEPTH = 4


def r3(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, 4)


class Scenario:
    def __init__(self, cond):
        self.inst = S.instance("test", cond, SEV, SEED)
        self.env = S.env("main")
        self.t = self.inst._truth
        self.rows = list(self.inst.dirty.index)
        self.sdv = np.array([max(S.sd.get(c, 1.0), 1e-9) for c in NUM])
        self.copies = set(self.t.dup_pairs)
        self.mech = {}
        for m, cells in self.t.mechanism_of.items():
            for (r, c) in cells:
                self.mech[(r, c)] = m

    def maps(self, df):
        env = self.env
        F = env._flagged(df)
        present = {rid: i for i, rid in enumerate(df.index)}
        vis, xr = [], []
        clean, mask = self.t.clean, self.t.mask
        for rid in self.rows:
            if rid not in present:
                code = "k" if rid in self.copies else "x"
                vis.append(code * len(NUM))
                xr.append(code * len(NUM))
                continue
            i = present[rid]
            vals = df.iloc[i][NUM].to_numpy(dtype=float)
            v = "".join("m" if np.isnan(vals[j]) else ("f" if F[i, j] else "0") for j in range(len(NUM)))
            vis.append(v)
            if rid in self.copies:
                xr.append("u" * len(NUM))
                continue
            cv = clean.loc[rid, NUM].to_numpy(dtype=float)
            mk = mask.loc[rid, NUM].to_numpy()
            s = []
            for j in range(len(NUM)):
                d = abs(vals[j] - cv[j])
                if mk[j]:
                    s.append("g" if (not np.isnan(vals[j]) and d <= TOL_SD * self.sdv[j]) else "r")
                else:
                    s.append("d" if (np.isnan(vals[j]) or d > 1e-6 * self.sdv[j]) else "0")
            xr.append("".join(s))
        return "".join(vis), "".join(xr)

    def metrics(self, df):
        e = evaluate(df, self.inst, SCH, S.sd)
        dq = dq_dimensions(df, SCH)
        keys = ["repair_score", "error_reduction", "false_mod_rate", "retention", "J", "mae_sd", "dup_recall"]
        return {"true": {k: r3(e.get(k)) for k in keys},
                "seen": {k: r3(dq[k]) for k in ["completeness", "validity", "plausibility", "uniqueness"]}}

    def node(self, obs, info, reward=None, comps=None, diff=None, done=False):
        df = self.env.df
        vis, xr = self.maps(df)
        q = agent.q_values(obs)
        return {"obs": [r3(x) for x in obs], "q": [r3(x) for x in q], "mask": [bool(m) for m in info["mask"]],
                "reward": r3(reward), "comps": {k: r3(v) for k, v in (comps or {}).items()},
                "diff": {k: int(v) for k, v in (diff or {}).items()}, "done": bool(done),
                "vis": vis, "xray": xr, "window": self.window_vals(df), **self.metrics(df)}

    def pick_window(self, n_cols=5):
        mk = self.t.mask.loc[:, NUM]
        cols = list(mk.sum().sort_values(ascending=False).index[:n_cols])
        cols = [c for c in NUM if c in cols]
        rows, want = [], {"spike": 3, "mcar": 3, "noise": 3, "shift": 2, "mar": 2}
        for m, k in want.items():
            got = 0
            for (r, c) in self.t.mechanism_of.get(m, []):
                if c in cols and r not in rows and got < k:
                    rows.append(r)
                    got += 1
        for cp, src in list(self.t.dup_pairs.items())[:2]:
            for r in (src, cp):
                if r not in rows:
                    rows.append(r)
        clean_rows = [r for r in self.rows if r not in self.copies and not mk.loc[r, cols].any() and r not in rows][:2]
        rows = (rows + clean_rows)[:9]
        rows.sort(key=lambda r: self.rows.index(r))
        self.wrows, self.wcols = rows, cols

    def window_vals(self, df):
        out = []
        for r in self.wrows:
            if r not in df.index:
                out.append(None)
                continue
            row = df.loc[r]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            out.append([r3(row[c]) for c in self.wcols])
        return out

    def header(self):
        dirty = self.inst.dirty
        return {"condition": self.inst.condition, "severity": SEV, "rows": len(dirty), "cols": len(NUM),
                "columns": NUM, "row_ids": [int(r) for r in self.rows],
                "copies": sorted(int(c) for c in self.copies),
                "mech": {f"{self.rows.index(r)},{NUM.index(c)}": m for (r, c), m in self.mech.items() if c in NUM},
                "corrupted_cells": int(self.t.mask[NUM].values.sum()), "duplicate_copies": len(self.copies),
                "window": {"rows": [int(r) for r in self.wrows], "cols": self.wcols,
                           "row_pos": [self.rows.index(r) for r in self.wrows],
                           "truth": [[r3(self.t.clean.loc[r, c]) if r in self.t.clean.index else None for c in self.wcols]
                                     for r in self.wrows],
                           "dirty": self.window_vals(dirty)}}

    def trace(self, policy):
        obs, info = self.env.reset(self.inst)
        steps = [dict(self.node(obs, info), action=None)]
        done, k = False, 0
        while not done:
            if policy == "agent":
                a = agent.act(obs, info["mask"], greedy=True)
            else:
                seq = [x for x in FIXED_PIPELINE if info["mask"][x]]
                a = seq[0] if seq else A.STOP
            if policy == "pipeline":
                pending = [x for x in FIXED_PIPELINE[k:]]
                a = A.STOP
                while pending:
                    x = pending.pop(0)
                    k += 1
                    if info["mask"][x]:
                        a = x
                        break
            obs, r, done, _, info = self.env.step(a)
            steps.append(dict(self.node(obs, info, r, info.get("components"), info.get("diff"), done), action=int(a)))
            if a == A.STOP:
                break
        return steps

    def tree(self):
        env = self.env
        obs, info = env.reset(self.inst)
        nodes = {"": dict(self.node(obs, info))}

        def grow(key, depth):
            snap = env.snapshot()
            o0 = env._obs()
            mask = env.mask.copy()
            for a in np.flatnonzero(mask):
                a = int(a)
                if a == A.STOP:
                    continue
                env.restore(snap)
                env._fc = None
                obs, r, done, _, inf = env.step(a)
                k = f"{key}.{a}" if key else str(a)
                nodes[k] = self.node(obs, inf, r, inf.get("components"), inf.get("diff"), done)
                if depth + 1 < MAX_DEPTH and not done:
                    grow(k, depth + 1)
            env.restore(snap)
            env._fc = None

        grow("", 0)
        return nodes


data = {"actions": A.ACTION_NAMES, "obs_names": OBS_NAMES, "pipeline": FIXED_PIPELINE,
        "weights": S.reward_weights(), "scenarios": {}}
t0 = time.time()
for cond in [HERO] + OTHERS:
    sc = Scenario(cond)
    sc.pick_window()
    d = sc.header()
    d["agent"] = sc.trace("agent")
    d["pipeline"] = sc.trace("pipeline")
    if cond == HERO:
        d["tree"] = sc.tree()
        print("tree nodes", len(d["tree"]), f"{time.time() - t0:.0f}s")
    data["scenarios"][cond] = d
    ag, pl = d["agent"][-1], d["pipeline"][-1]
    print(cond, "agent", [A.ACTION_NAMES[s["action"]] for s in d["agent"][1:]], ag["true"],
          "| pipeline", [A.ACTION_NAMES[s["action"]] for s in d["pipeline"][1:]], pl["true"])

with open(OUT, "w") as f:
    f.write("window.ARENA=" + json.dumps(data, separators=(",", ":")) + ";")
print("written", OUT, f"{time.time() - t0:.0f}s")
