#!/usr/bin/env python3
"""
AutoFeature Mini-Lab - PHASE 1+2 in ONE file (Kaggle-ready).   af_lab.py

Arms (pre-registered, see autofeature_minilab_spec.md):
    R        random proposals from the grammar          + online-FDR gate
    L-naive  LLM (Ollama, Qwen2.5-7B) proposals         + naive gate (keep if DEV AUC goes up)
    L-FDR    LLM proposals                              + online-FDR gate (LORD++), materiality, sign-flip p-value
Every arm: 60 evaluated proposals per run, 20% of them permuted-real DECOYS (same schedule across arms for a given run),
proxy screen (10% IP subsample) -> full DEV test. SEALED is never loaded here.

Usage (examples)
    python af_lab.py --dry-run
    python af_lab.py --jobs "R:1-5"                      # no LLM needed
    python af_lab.py --jobs "L-FDR:1-5"                  # starts Ollama, pulls qwen2.5:7b
    python af_lab.py --jobs "L-naive:1-5"
    python af_lab.py --report                            # aggregate all finished runs
Resumable: re-run the same command after a crash/timeout; finished proposals are replayed, not recomputed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
TEST = os.environ.get("AF_TEST") == "1"                      # tiny smoke-test mode (synthetic data); never on Kaggle
SEED = 42

# =============================================================================
# 1. FROZEN PHASE 0 CONSTANTS (from spec_freeze.json / proxy_check.csv). No labels-derived priors are embedded.
# =============================================================================
F = dict(
    hours_train=5, hours_eval=2, es_frac=0.12,
    neg_train=0.1, neg_eval=0.3, rounds=500, early=40, spw_full=10.0,
    proxy_mod=10, proxy_neg_train=0.3,
    materiality=0.00021865718476891195,                       # 2 x ceiling seed sd (Phase 0)
    dev_baseline=0.970396967505926, dev_ceiling=0.9847143092101822,
    proxy_theta=0.0005,                                       # promote to full test if proxy dAUC >= theta (recall .97 on Phase 0)
    blocks=12, fdr_alpha=0.10, decoy_frac=0.20,
)
if TEST:
    F.update(neg_train=0.5, neg_eval=1.0, rounds=25, early=5, proxy_mod=3, proxy_neg_train=0.8,
             materiality=0.002, proxy_theta=0.0)
WINDOW_DAY = "2017-11-09"                                     # DEV only
DAY_START_ROW = 131_886_953
SKIP_MARGIN = 6_000_000
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.1, num_leaves=31, max_depth=-1, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, max_bin=63, verbose=-1)
ARMS = ("R", "L-naive", "L-FDR", "R-naive")
MAX_ATTEMPTS = 6
FAIL_LIMIT = 30
TEMP_CAP = 1.2

# ---- EDIT THIS PER NOTEBOOK (used when no --jobs argument is given, e.g. Kaggle "Save & Run All") -------------------
DEFAULT_JOBS = "R-naive:1-5"        # notebook A: "R:1-5"   notebook B: "L-FDR:1-5"   notebook C: "L-naive:1-5"   notebook D: "R-naive:1-5"
# (env var AF_JOBS or the --jobs argument override it)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def auc(y, s) -> float:
    return float(roc_auc_score(y, s))


# =============================================================================
# 2. DATA: window by timestamp + keyed obfuscation (identical to Phase 0, so the baseline reproduces)
# =============================================================================
def find_file(name: str) -> Path:
    roots = [Path(os.environ.get("TD_INPUT", "/kaggle/input")), Path("."), Path("data")]
    for root in roots:
        if root.exists():
            hits = sorted(root.rglob(name), key=lambda h: ("talkingdata" not in str(h).lower(), len(h.parts)))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{name} not found (attach the TalkingData competition data or set TD_INPUT)")


def to_seconds(s: pd.Series) -> np.ndarray:
    return pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S").values.astype("datetime64[s]").astype(np.int64)


def load_dev_window() -> pd.DataFrame:
    f = find_file("train.csv")
    lo, hi = f"{WINDOW_DAY} 08:00:00", f"{WINDOW_DAY} 16:00:00"
    skip = 0 if TEST else max(0, DAY_START_ROW - SKIP_MARGIN)
    log(f"window: scanning {f} from row {skip:,}")
    dt = dict(ip="uint32", app="uint16", device="uint16", os="uint16", channel="uint16", is_attributed="uint8")
    rd = pd.read_csv(f, skiprows=range(1, skip + 1) if skip else None, dtype=dt, chunksize=200_000 if TEST else 4_000_000,
                     usecols=["ip", "app", "device", "os", "channel", "click_time", "is_attributed"])
    parts, first = [], True
    for ch in rd:
        ct = ch["click_time"]
        if first:
            first = False
            if skip and ct.iloc[0] >= lo:
                raise RuntimeError(f"scan started at {ct.iloc[0]} >= {lo}; raise SKIP_MARGIN")
        m = (ct >= lo) & (ct < hi)
        if m.any():
            parts.append(ch[m])
        if ct.iloc[-1] >= hi:
            break
    df = pd.concat(parts, ignore_index=True)
    t0 = int(to_seconds(pd.Series([lo]))[0])
    df["t"] = (to_seconds(df.pop("click_time")) - t0).astype(np.int32)
    if not np.all(df["t"].to_numpy()[1:] >= df["t"].to_numpy()[:-1]):
        df = df.iloc[np.argsort(df["t"].to_numpy(), kind="stable")].reset_index(drop=True)
    log(f"window: {len(df):,} rows, positives {df['is_attributed'].mean():.4%}")
    return df


def window_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    W: Dict[str, np.ndarray] = {}
    for i, c in enumerate(["ip", "app", "device", "os", "channel"]):
        rs = np.random.RandomState(SEED + 100 + i)
        mult = np.uint64(int(rs.randint(1, 2 ** 31)) * 2 + 1)
        salt = np.uint64(int(rs.randint(0, 2 ** 31)))
        scr = (df[c].to_numpy().astype(np.uint64) * mult + salt) & np.uint64(0xFFFFFFFF)
        W[f"c{i}"] = np.unique(scr, return_inverse=True)[1].astype(np.int32).reshape(-1)
    W["t"] = df["t"].to_numpy().astype(np.int32)
    W["h"] = (W["t"] // 3600).astype(np.int32)
    W["y"] = df["is_attributed"].to_numpy().astype(np.uint8)
    return W


def get_window(cache_dir: Path) -> Dict[str, np.ndarray]:
    p = cache_dir / f"W_{WINDOW_DAY}.npz"
    if p.exists():
        log(f"window: cache {p}")
        z = np.load(p)
        return {k: z[k] for k in z.files}
    W = window_arrays(load_dev_window())
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"W_{WINDOW_DAY}.tmp.npz"
    np.savez(tmp, **W)
    os.replace(tmp, p)
    return W


# =============================================================================
# 3. GRAMMAR (same ops as Phase 0; the proposer can only emit these JSON specs)
# =============================================================================
KEYS = ["c0", "c1", "c2", "c3", "c4", "h"]
LAGS, ROLL_W = (1, 2, 3), (60, 600, 3600)
BASIC_OPS = ("count", "nunique", "cumcount", "roll")
ALL_OPS = ("count", "nunique", "cumcount", "lag", "roll", "ratio")

GRAMMAR_PROMPT = """Propose ONE feature as a JSON object. Columns: c0..c4 (anonymous categorical IDs) and h (hour index 0..7).
Click rows are time-ordered events; the target is whether the click converted. Allowed specs:
 {"op":"count","keys":[...]}                      rows sharing the same key values (whole window)
 {"op":"nunique","keys":[...],"target":"cX"}      distinct target values within the key group
 {"op":"cumcount","keys":[...]}                   running index of the row inside its key group
 {"op":"lag","keys":[...],"k":1|2|3,"dir":"next"|"prev"}   seconds to the k-th next/previous row of the group
 {"op":"roll","keys":[...],"w":60|600|3600}       rows of the group in the previous w seconds
 {"op":"ratio","num":<count|nunique|cumcount|roll spec>,"den":<same>}   num / (den + 1)
keys: 1-4 distinct names from [c0,c1,c2,c3,c4,h]. Return JSON only."""

_LEAF = {"type": "object", "properties": {
    "op": {"type": "string", "enum": list(BASIC_OPS)},
    "keys": {"type": "array", "items": {"type": "string", "enum": KEYS}, "minItems": 1, "maxItems": 4},
    "target": {"type": "string", "enum": KEYS}, "w": {"type": "integer", "enum": list(ROLL_W)}}, "required": ["op", "keys"]}
SPEC_SCHEMA = {"type": "object", "properties": {
    "op": {"type": "string", "enum": list(ALL_OPS)},
    "keys": {"type": "array", "items": {"type": "string", "enum": KEYS}, "minItems": 1, "maxItems": 4},
    "target": {"type": "string", "enum": KEYS}, "k": {"type": "integer", "enum": list(LAGS)},
    "dir": {"type": "string", "enum": ["next", "prev"]}, "w": {"type": "integer", "enum": list(ROLL_W)},
    "num": _LEAF, "den": _LEAF}, "required": ["op"]}


def spec_id(spec: dict) -> str:
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


def normalize(spec: Any, nested: bool = False) -> Tuple[bool, str, Optional[dict]]:
    """Strict validation; returns a clean canonical spec (extra fields rejected, keys sorted)."""
    try:
        if not isinstance(spec, dict):
            return False, "not an object", None
        op = spec.get("op")
        if op not in ALL_OPS or (nested and op not in BASIC_OPS):
            return False, f"bad op {op!r}", None
        if op == "ratio":
            if set(spec) != {"op", "num", "den"}:
                return False, "ratio needs exactly op/num/den", None
            ok1, m1, n = normalize(spec["num"], True)
            ok2, m2, d = normalize(spec["den"], True)
            if not (ok1 and ok2):
                return False, m1 or m2, None
            if n == d:
                return False, "trivial ratio", None
            return True, "", {"op": "ratio", "num": n, "den": d}
        keys = spec.get("keys")
        if (not isinstance(keys, list) or not 1 <= len(keys) <= 4 or len(set(keys)) != len(keys)
                or any(k not in KEYS for k in keys)):
            return False, "bad keys", None
        out: Dict[str, Any] = {"op": op, "keys": sorted(keys)}
        allowed = {"op", "keys"}
        if op == "nunique":
            if spec.get("target") not in KEYS or spec["target"] in keys:
                return False, "bad target", None
            out["target"] = spec["target"]
            allowed.add("target")
        elif op == "lag":
            if spec.get("k") not in LAGS or isinstance(spec.get("k"), bool) or spec.get("dir") not in ("next", "prev"):
                return False, "bad lag", None
            out["k"], out["dir"] = int(spec["k"]), spec["dir"]
            allowed |= {"k", "dir"}
        elif op == "roll":
            if spec.get("w") not in ROLL_W or isinstance(spec.get("w"), bool):
                return False, "bad window", None
            out["w"] = int(spec["w"])
            allowed.add("w")
        if set(spec) - allowed:
            return False, f"unexpected fields {sorted(set(spec) - allowed)}", None
        return True, "", out
    except Exception as e:
        return False, repr(e), None


def _codes(cols):
    key = cols[0].astype(np.int64)
    for v in cols[1:]:
        key = key * (int(v.max()) + 1) + v.astype(np.int64)
    return pd.factorize(key)[0].astype(np.int64)


def _cumcount(c):
    order = np.argsort(c, kind="stable")
    cs = c[order]
    start = np.r_[True, cs[1:] != cs[:-1]]
    idx = np.arange(len(c))
    first = np.maximum.accumulate(np.where(start, idx, 0))
    out = np.empty(len(c), np.int32)
    out[order] = idx - first
    return out


def _deltas(c, t, steps=(1, 2, 3)):
    n = len(c)
    order = np.lexsort((t, c))
    cs, ts = c[order], t[order]
    out = {}
    for k in steps:
        nxt = np.full(n, np.nan, np.float32)
        prv = np.full(n, np.nan, np.float32)
        same = cs[k:] == cs[:-k]
        d = (ts[k:] - ts[:-k]).astype(np.float32, copy=False)
        d[~same] = np.nan
        nxt[: n - k] = d
        prv[k:] = d
        a, b = np.empty(n, np.float32), np.empty(n, np.float32)
        a[order], b[order] = nxt, prv
        out[f"next{k}"], out[f"prev{k}"] = a, b
    return out


def _nunique(a, b):
    bm = int(b.max()) + 1
    u = np.unique(a * bm + b)
    cnt = np.bincount(u // bm, minlength=int(a.max()) + 1)
    return cnt[a].astype(np.float32, copy=False)


def _roll(code, t, w):
    n = len(code)
    order = np.lexsort((t, code))
    cs, ts = code[order].astype(np.int64), t[order].astype(np.int64)
    key = cs * 65536 + ts
    lo = np.searchsorted(key, cs * 65536 + np.maximum(ts - w, 0), side="left")
    out = np.empty(n, np.float32)
    out[order] = (np.arange(n) - lo).astype(np.float32)
    return out


def _basic(spec, W, cache):
    k = tuple(spec["keys"])
    if k not in cache:
        cache[k] = _codes([W[x] for x in k])
    code, op = cache[k], spec["op"]
    if op == "count":
        return np.bincount(code)[code].astype(np.float32)
    if op == "cumcount":
        return _cumcount(code).astype(np.float32)
    if op == "nunique":
        return _nunique(code, W[spec["target"]].astype(np.int64))
    if op == "lag":
        return _deltas(code, W["t"], steps=(spec["k"],))[f"{spec['dir']}{spec['k']}"]
    return _roll(code, W["t"], spec["w"])


def compute(spec: dict, W: Dict[str, np.ndarray]) -> np.ndarray:
    cache: dict = {}
    if spec["op"] == "ratio":
        return (_basic(spec["num"], W, cache) / (_basic(spec["den"], W, cache) + 1.0)).astype(np.float32)
    return _basic(spec, W, cache)


def make_decoy(arr: np.ndarray, seed: int) -> np.ndarray:
    return arr[np.random.RandomState(seed).permutation(len(arr))]


def sample_spec(rng) -> dict:
    def keys():
        n = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.35, 0.30, 0.10]))
        return sorted(str(k) for k in rng.choice(KEYS, n, replace=False))

    def basic(op=None):
        op = op or str(rng.choice(BASIC_OPS))
        s: Dict[str, Any] = dict(op=op, keys=keys())
        if op == "nunique":
            s["target"] = str(rng.choice([k for k in KEYS if k not in s["keys"]]))
        if op == "roll":
            s["w"] = int(rng.choice(ROLL_W))
        return s

    while True:
        op = str(rng.choice(ALL_OPS, p=[0.20, 0.20, 0.10, 0.20, 0.15, 0.15]))
        if op == "ratio":
            s = dict(op="ratio", num=basic(), den=basic())
        elif op == "lag":
            s = dict(op="lag", keys=keys(), k=int(rng.choice(LAGS)), dir=str(rng.choice(["next", "prev"])))
        else:
            s = basic(op)
        ok, _, clean = normalize(s)
        if ok:
            return clean


# =============================================================================
# 4. FOLD + MODEL (one fold per window: train hours 8-12, ES = last 12%, eval = hours 13-14)
# =============================================================================
def _sub(y, lo, hi, frac, rng):
    yy = y[lo:hi]
    pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
    if frac < 1.0:
        neg = rng.choice(neg, int(round(frac * len(neg))), replace=False)
    return np.sort(np.r_[pos, neg]) + lo


class Track:
    """One evaluation track (FULL window or 10%-IP PROXY window): fold indices + raw baseline matrices."""

    def __init__(self, W, neg_train, neg_eval):
        y, t = W["y"], W["t"]
        a = int(np.searchsorted(t, 3600 * F["hours_train"], "left"))
        b = int(np.searchsorted(t, 3600 * (F["hours_train"] + F["hours_eval"]), "left"))
        es0 = a - int(F["es_frac"] * a)
        self.neg_train = neg_train
        self.idx = (_sub(y, 0, es0, neg_train, np.random.RandomState(SEED + 13)),
                    _sub(y, es0, a, neg_eval, np.random.RandomState(SEED + 7)),
                    _sub(y, a, b, neg_eval, np.random.RandomState(SEED + 8)))
        self.y = tuple(y[i] for i in self.idx)
        self.base = tuple(np.column_stack([W[n][i] for n in ("c1", "c2", "c3", "c4")]).astype(np.float32) for i in self.idx)
        self.yev = self.y[2]

    def col(self, arr: np.ndarray):
        return tuple(arr[i].astype(np.float32)[:, None] for i in self.idx)

    def fit(self, extras: list, seed: int) -> dict:
        mats = [np.ascontiguousarray(np.column_stack([self.base[k]] + [e[k] for e in extras]), dtype=np.float32)
                for k in range(3)]
        p = {**PARAMS, "scale_pos_weight": F["spw_full"] * self.neg_train, "seed": SEED + int(seed)}
        dp = dict(max_bin=p["max_bin"], verbose=-1, feature_pre_filter=False)
        d_tr = lgb.Dataset(mats[0], self.y[0], params=dp, free_raw_data=True).construct()
        d_es = lgb.Dataset(mats[1], self.y[1], reference=d_tr, params=dp, free_raw_data=True).construct()
        m = lgb.train(p, d_tr, num_boost_round=F["rounds"], valid_sets=[d_es], valid_names=["es"],
                      callbacks=[lgb.early_stopping(F["early"], verbose=False)])
        bi = int(m.best_iteration or F["rounds"])
        pe = m.predict(mats[2], num_iteration=bi).astype(np.float32)
        return dict(pred=pe, auc=auc(self.yev, pe), iters=bi)


def block_aucs(y, p, nb):
    e = np.linspace(0, len(y), nb + 1).astype(int)
    return np.array([auc(y[a:b], p[a:b]) if 0 < y[a:b].sum() < b - a else np.nan for a, b in zip(e[:-1], e[1:])])


_SIGNS: Dict[int, np.ndarray] = {}


def signflip_p(d: np.ndarray) -> float:
    """Exact one-sided sign-flip test of mean(d) > 0 over per-block deltas (12 blocks -> 4096 patterns)."""
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 4:
        return 1.0
    if n not in _SIGNS:
        _SIGNS[n] = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    return float(np.mean((_SIGNS[n] @ d) / n >= d.mean() - 1e-15))


# =============================================================================
# 5. ONLINE FDR (LORD++, Ramdas et al. 2017)
# =============================================================================
def _gamma(j: int) -> float:
    j = max(int(j), 1)
    return 0.07720838 * np.log(max(j, 2)) / (j * np.exp(np.sqrt(np.log(j))))


class Lord:
    def __init__(self, alpha: float):
        self.alpha, self.w0, self.rej = alpha, alpha / 2.0, []

    def alpha_t(self, t: int) -> float:
        a = _gamma(t) * self.w0
        if self.rej:
            a += (self.alpha - self.w0) * _gamma(t - self.rej[0])
            a += sum(self.alpha * _gamma(t - r) for r in self.rej[1:])
        return float(a)


# =============================================================================
# 6. PROPOSERS: random sampler, mock, Ollama (Qwen2.5-7B)
# =============================================================================
class Ollama:
    def __init__(self, url: str, model: str, timeout: int = 300):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout
        self.tokens = {"prompt": 0, "completion": 0}

    def _get(self, path):
        with urllib.request.urlopen(urllib.request.Request(self.url + path), timeout=5) as r:
            return json.loads(r.read().decode())

    def alive(self) -> bool:
        try:
            self._get("/api/tags")
            return True
        except Exception:
            return False

    def ensure_ready(self, start: bool, install: bool) -> None:
        if not self.alive():
            if not start:
                raise RuntimeError(f"Ollama unreachable at {self.url} (start it or pass --start-ollama)")
            if shutil.which("ollama") is None:
                if not install:
                    raise RuntimeError("ollama binary missing (pass --install-ollama)")
                log("installing Ollama ...")
                subprocess.run("apt-get update -qq && apt-get install -y -qq zstd curl && "
                               "curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
            env = os.environ.copy()
            Path("/tmp/ollama_models").mkdir(parents=True, exist_ok=True)
            env.setdefault("OLLAMA_MODELS", "/tmp/ollama_models")
            subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama_serve.log", "a"), stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
            for _ in range(60):
                if self.alive():
                    break
                time.sleep(1)
            else:
                raise RuntimeError("ollama serve did not start in 60 s (see /tmp/ollama_serve.log)")
        have = [m.get("name", "") for m in self._get("/api/tags").get("models", [])]
        if not any(m == self.model or m.startswith(self.model + ":") for m in have):
            log(f"pulling {self.model} ...")
            subprocess.run(["ollama", "pull", self.model], check=True)
        try:
            log("GPU: " + subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().replace("\n", " | "))
        except Exception:
            pass

    def chat(self, messages, temperature=0.6, schema=None, num_predict=200) -> str:
        payload: Dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                   "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": 4096}}
        if schema is not None:
            payload["format"] = schema
        def post(pl):
            req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(pl).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.loads(r.read().decode())
                self.tokens["prompt"] += d.get("prompt_eval_count", 0)
                self.tokens["completion"] += d.get("eval_count", 0)
                return d.get("message", {}).get("content", "").strip()
        try:
            return post(payload)
        except urllib.error.HTTPError as e:
            if schema is not None and e.code in (400, 422):          # older Ollama: plain JSON mode
                payload["format"] = "json"
                return post(payload)
            raise


def parse_json(text: str) -> Any:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a != -1 and b > a:
            return json.loads(s[a:b + 1])
        raise


def fmt_delta(rec: dict) -> str:
    if rec["status"] == "accepted":
        return f"ACCEPTED ({round(rec['d_full'], 3):+.3f})"
    if rec["status"] == "rejected":
        return f"rejected ({round(rec['d_full'], 3):+.3f})"
    return "screened out (no gain)"


def build_messages(i: int, n: int, history: List[dict]) -> List[dict]:
    """Quantized feedback only: outcome + dAUC rounded to 3 decimals. No absolute AUCs, no ceiling, no priors."""
    ops = {o: 0 for o in ALL_OPS}
    for h in history:
        ops[h["spec"]["op"]] = ops.get(h["spec"]["op"], 0) + 1
    least = min(ops, key=lambda k: ops[k])
    acc = [h for h in history if h["status"] == "accepted"]
    lines = [f"Proposal {i} of {n}.", "Accepted features so far (do not repeat): "
             + (", ".join(json.dumps(h["spec"], sort_keys=True) for h in acc[-8:]) if acc else "none yet")]
    if history:
        lines.append("Recent results:")
        for h in history[-10:]:
            lines.append(f"  {json.dumps(h['spec'], sort_keys=True)} -> {fmt_delta(h)}")
    lines.append(f"Operator '{least}' is the least explored so far. Combine different key sets. Output ONE new JSON spec.")
    return [{"role": "system", "content": GRAMMAR_PROMPT}, {"role": "user", "content": "\n".join(lines)}]


# =============================================================================
# 7. THE LAB: one (arm, run) job
# =============================================================================
class Lab:
    def __init__(self, W: Dict[str, np.ndarray]):
        t0 = time.time()
        self.W = W
        self.Wp = {k: v[(W["c0"] % F["proxy_mod"]) == 0] for k, v in W.items()}
        self.full = Track(W, F["neg_train"], F["neg_eval"])
        self.prox = Track(self.Wp, F["proxy_neg_train"], 1.0)
        log(f"tracks ready in {time.time() - t0:.0f}s | full train/ES/eval {[len(i) for i in self.full.idx]} "
            f"(eval pos {int(self.full.yev.sum()):,}) | proxy {[len(i) for i in self.prox.idx]} (eval pos {int(self.prox.yev.sum()):,})")

    # -- stack state ------------------------------------------------------------------------------------------------
    def reset(self):
        self.stack: List[dict] = []
        self.ref_seed = 0
        self.ref: Dict[str, Any] = {}

    def refit(self, seed: int):
        self.ref_seed = seed
        f = self.full.fit([s["full"] for s in self.stack], seed)
        p = self.prox.fit([s["prox"] for s in self.stack], seed)
        self.ref = dict(full_pred=f["pred"], full_auc=f["auc"], prox_auc=p["auc"])
        return f["auc"], p["auc"]

    def columns(self, spec: dict, is_decoy: bool, dseed: int):
        ap = compute(spec, self.Wp)
        fin = float(np.isfinite(ap).mean())
        if is_decoy:
            ap = make_decoy(ap, dseed)
        return ap, fin

    def full_cols(self, spec: dict, is_decoy: bool, dseed: int):
        af = compute(spec, self.W)
        return make_decoy(af, dseed) if is_decoy else af

    def add_to_stack(self, spec, is_decoy, dseed, mats_full, mats_prox):
        self.stack.append(dict(spec=spec, is_decoy=is_decoy, dseed=dseed, full=mats_full, prox=mats_prox))

    # -- one proposal ------------------------------------------------------------------------------------------------
    def evaluate(self, spec: dict, is_decoy: bool, dseed: int, gate: str, lord: Lord, n_tests: int) -> dict:
        t0 = time.time()
        ap, fin = self.columns(spec, is_decoy, dseed)
        mp = self.prox.col(ap)
        del ap
        rp = self.prox.fit([s["prox"] for s in self.stack] + [mp], self.ref_seed)
        d_proxy = rp["auc"] - self.ref["prox_auc"]
        rec = dict(finite_frac=round(fin, 4), d_proxy=round(d_proxy, 6))
        if d_proxy < F["proxy_theta"]:
            rec.update(status="screened", d_full=None, p=None, alpha_t=None, secs=round(time.time() - t0, 1))
            return rec
        af = self.full_cols(spec, is_decoy, dseed)
        mf = self.full.col(af)
        del af
        rc = self.full.fit([s["full"] for s in self.stack] + [mf], self.ref_seed)
        d_full = rc["auc"] - self.ref["full_auc"]
        blk = block_aucs(self.full.yev, rc["pred"], F["blocks"]) - block_aucs(self.full.yev, self.ref["full_pred"], F["blocks"])
        p = signflip_p(blk)
        t_idx = n_tests + 1
        alpha_t = lord.alpha_t(t_idx)
        if gate == "naive":
            accept = rc["auc"] > self.ref["full_auc"]
        else:
            accept = bool(p <= alpha_t and d_full >= F["materiality"])
        rec.update(status="accepted" if accept else "rejected", d_full=round(d_full, 6), p=round(p, 6),
                   alpha_t=round(alpha_t, 6), t_test=t_idx, cand_seed=self.ref_seed,
                   blocks_pos=int(np.sum(blk[np.isfinite(blk)] > 0)), cand_auc=round(rc["auc"], 6))
        if accept:
            self.add_to_stack(spec, is_decoy, dseed, mf, mp)
            if gate == "naive":                                       # ratchet: keep the (lucky) candidate as the new reference
                self.ref.update(full_pred=rc["pred"], full_auc=rc["auc"], prox_auc=rp["auc"])
            else:
                self.refit(self.ref_seed + 1)                         # fresh seed: no winner's-curse reference
        rec["secs"] = round(time.time() - t0, 1)
        return rec


def replay(lab: Lab, recs: List[dict], gate: str, lord: Lord) -> int:
    """Rebuild stack/reference/FDR state from the trial log after a restart. Returns the number of full tests."""
    lab.reset()
    lab.refit(0)
    n_tests = 0
    for r in recs:
        if r.get("t_test"):
            n_tests = max(n_tests, r["t_test"])
        if r["status"] != "accepted":
            continue
        spec = r["spec"]
        mf = lab.full.col(lab.full_cols(spec, r["is_decoy"], r["dseed"]))
        ap, _ = lab.columns(spec, r["is_decoy"], r["dseed"])
        mp = lab.prox.col(ap)
        lab.add_to_stack(spec, r["is_decoy"], r["dseed"], mf, mp)
        if gate == "fdr":
            lord.rej.append(r["t_test"])
            lab.refit(lab.ref_seed + 1)
        else:
            lab.ref_seed = r["cand_seed"]
            f = lab.full.fit([s["full"] for s in lab.stack], r["cand_seed"])
            p = lab.prox.fit([s["prox"] for s in lab.stack], r["cand_seed"])
            lab.ref.update(full_pred=f["pred"], full_auc=f["auc"], prox_auc=p["auc"])
    return n_tests


def parse_jobs(s: str) -> List[Tuple[str, int]]:
    jobs = []
    for part in s.split(","):
        arm, _, runs = part.strip().rpartition(":")
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r}; choose from {ARMS}")
        for r in runs.split("+"):
            if "-" in r:
                a, b = r.split("-")
                jobs += [(arm, k) for k in range(int(a), int(b) + 1)]
            else:
                jobs.append((arm, int(r)))
    return jobs


def run_job(lab: Lab, arm: str, run: int, n: int, work: Path, llm: Optional[Ollama], mock: bool, deadline: float) -> bool:
    gate = "naive" if arm in ("L-naive", "R-naive") else "fdr"
    tag = f"{arm}_{run}"
    path = work / f"trials_{tag}.jsonl"
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
    valid = [r for r in recs if r.get("status") in ("screened", "accepted", "rejected")]
    done_flag = work / f"final_{tag}.json"
    if done_flag.exists():
        log(f"{tag}: already finished")
        return True
    lord = Lord(F["fdr_alpha"])
    n_tests = replay(lab, valid, gate, lord)
    log(f"=== {tag} | gate={gate} | resumed {len(valid)}/{n} proposals, stack {len(lab.stack)} ===")
    rng_prop = np.random.RandomState(7919 * run + ARMS.index("R" if arm == "R-naive" else arm))
    for _ in range(len(valid)):                                       # advance proposer RNG consistently on resume
        sample_spec(rng_prop)
    decoy_mask = np.random.RandomState(104729 * run + 13).rand(n) < F["decoy_frac"]
    seen = {(r["id"], r["is_decoy"]) for r in valid}
    fail_streak = 0
    t_job = time.time()
    n_dup = 0
    while len(valid) < n:
        if time.time() > deadline:
            log(f"{tag}: wall-clock guard reached; progress saved ({len(valid)}/{n}). Re-run to resume.")
            return False
        i = len(valid) + 1
        is_decoy = bool(decoy_mask[i - 1])
        n_dup = 0
        spec, why = None, ""
        if arm in ("R", "R-naive") or mock:
            for _ in range(50):
                cand = sample_spec(rng_prop)
                if (spec_id(cand), is_decoy) not in seen:
                    spec = cand
                    break
        else:
            msgs = build_messages(i, n, valid)
            for attempt in range(MAX_ATTEMPTS):
                try:
                    raw = llm.chat(msgs, temperature=min(TEMP_CAP, 0.6 + 0.15 * attempt), schema=SPEC_SCHEMA)
                    ok, why, clean = normalize(parse_json(raw))
                    hint = None
                    if ok and (spec_id(clean), is_decoy) in seen:
                        ok, why, hint = False, "duplicate", clean
                        n_dup += 1
                    if ok:
                        spec = clean
                        break
                    extra = ""
                    if hint:
                        tried = [h["spec"] for h in valid if h["spec"]["op"] == hint["op"]][-15:]
                        extra = (" " + json.dumps(hint, sort_keys=True) + " was already tried. Choose a different key set or a different operator. Already tried with this operator: "
                                 + "; ".join(json.dumps(t, sort_keys=True) for t in tried) + ".")
                    msgs = msgs + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": f"Rejected ({why}).{extra} Output ONE valid, NEW JSON spec."}]
                except Exception as e:
                    why = repr(e)[:120]
        if spec is None:
            fail_streak += 1
            with path.open("a") as fh:
                fh.write(json.dumps(dict(status="proposal_failed", i=i, reason=why)) + "\n")
            log(f"{tag} #{i}: no valid proposal ({why})")
            if fail_streak >= FAIL_LIMIT:
                log(f"{tag}: {FAIL_LIMIT} consecutive proposal failures; stopping this job")
                return False
            continue
        fail_streak = 0
        sid = spec_id(spec)
        dseed = 1000003 * run + i
        rec = lab.evaluate(spec, is_decoy, dseed, gate, lord, n_tests)
        if rec.get("t_test"):
            n_tests = rec["t_test"]
            if rec["status"] == "accepted" and gate == "fdr":
                lord.rej.append(rec["t_test"])
        rec.update(arm=arm, run=run, i=i, id=sid, spec=spec, is_decoy=is_decoy, dseed=dseed, stack_size=len(lab.stack), n_dup=n_dup)
        with path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        valid.append(rec)
        seen.add((sid, is_decoy))
        log(f"{tag} #{i}/{n} {'DECOY ' if is_decoy else ''}{rec['status'].upper():9s} d_proxy={rec['d_proxy']:+.5f} "
            f"d_full={rec['d_full'] if rec['d_full'] is not None else float('nan'):+.5f} p={rec['p']} "
            f"a_t={rec['alpha_t']} | stack {len(lab.stack)} | {rec['secs']}s | {json.dumps(spec, sort_keys=True)[:90]}")
        gc.collect()

    # -- final, selection-free re-measurement of the DEV stack (fresh seeds) -----------------------------------------
    fresh = [lab.full.fit([s["full"] for s in lab.stack], 100 + k)["auc"] for k in range(3)]
    b0 = [lab.full.fit([], 100 + k)["auc"] for k in range(3)]
    base_m, final = float(np.mean(b0)), float(np.mean(fresh))
    tested = [r for r in valid if r["status"] in ("accepted", "rejected")]
    acc = [r for r in valid if r["status"] == "accepted"]
    dec_t = [r for r in tested if r["is_decoy"]]
    out = dict(arm=arm, run=run, n_proposals=len(valid), n_screened=sum(r["status"] == "screened" for r in valid),
               n_full_tests=len(tested), accepted_real=sum(not r["is_decoy"] for r in acc),
               accepted_decoys=sum(r["is_decoy"] for r in acc), decoys_tested=len(dec_t),
               decoy_fpr=(sum(r["status"] == "accepted" for r in dec_t) / len(dec_t)) if dec_t else None,
               dev_baseline_remeasured=base_m, dev_final_auc=final,
               dev_gap_closed_pct=100.0 * (final - base_m) / (F["dev_ceiling"] - base_m),
               model=(llm.model if llm else "random"),
               decoys_proposed=sum(r["is_decoy"] for r in valid),
               decoys_screened=sum(bool(r["is_decoy"]) and r["status"] == "screened" for r in valid),
               n_dup_total=sum(r.get("n_dup", 0) for r in valid),
               tokens=(dict(llm.tokens) if llm else None),
               accepted=[dict(spec=r["spec"], is_decoy=r["is_decoy"], dseed=r["dseed"], iter=r["i"]) for r in acc],
               minutes=round((time.time() - t_job) / 60, 1))
    done_flag.write_text(json.dumps(out, indent=2))
    log(f"{tag} FINAL: accepted real {out['accepted_real']} / decoys {out['accepted_decoys']} (of {out['decoys_tested']} tested) "
        f"| DEV AUC {base_m:.5f} -> {final:.5f} | {out['dev_gap_closed_pct']:.1f}% of gap")
    return True


# =============================================================================
# 8. REPORT + CLI
# =============================================================================
def report(work: Path) -> None:
    rows = [json.loads(p.read_text()) for p in sorted(work.glob("final_*.json"))]
    if not rows:
        print("no finished runs yet")
        return
    df = pd.DataFrame(rows)
    for c in ("decoys_proposed", "n_dup_total"):
        if c not in df:
            df[c] = 0
    df.drop(columns=["accepted"]).to_csv(work / "summary_runs.csv", index=False)
    g = df.groupby("arm").agg(runs=("run", "count"), gap_mean=("dev_gap_closed_pct", "mean"), gap_min=("dev_gap_closed_pct", "min"),
                              gap_max=("dev_gap_closed_pct", "max"), real_acc=("accepted_real", "mean"),
                              decoy_acc=("accepted_decoys", "mean"), decoys_tested=("decoys_tested", "sum"),
                              full_tests=("n_full_tests", "mean"),
                              decoys_proposed=("decoys_proposed", "sum"),
                              dup_total=("n_dup_total", "sum"))
    g["decoy_fpr"] = df.groupby("arm").apply(lambda d: d.accepted_decoys.sum() / max(d.decoys_tested.sum(), 1))
    try:
        txt = g.round(3).to_markdown()
    except Exception:
        txt = g.round(3).to_string()
    (work / "summary_arms.md").write_text(txt)
    print(g.round(3).to_string())


def main(argv=None) -> None:
    kaggle = Path("/kaggle/working").exists()
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="", help='e.g. "R:1-5" or "L-FDR:1-5" or "L-naive:1+3"')
    ap.add_argument("--n", type=int, default=60, help="evaluated proposals per run (pre-registered: 60)")
    ap.add_argument("--work-dir", default="/kaggle/working/af_lab" if kaggle else "./af_lab")
    ap.add_argument("--cache-dir", default="/tmp/af_cache" if kaggle else "./af_cache")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--start-ollama", action="store_true", default=kaggle)
    ap.add_argument("--install-ollama", action="store_true", default=kaggle)
    ap.add_argument("--mock-llm", action="store_true", help="LLM arms use the random sampler (smoke tests only)")
    ap.add_argument("--max-mins", type=float, default=700.0, help="wall-clock guard; resume by re-running")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a, _ = ap.parse_known_args(argv)                                   # tolerant of Jupyter's -f kernel.json
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report(work)
    if a.dry_run:
        rng = np.random.RandomState(0)
        bad = normalize({"op": "count", "keys": ["zz"]})[0]
        ok = all(normalize(sample_spec(rng))[0] for _ in range(200))
        lord = Lord(F["fdr_alpha"])
        log(f"dry-run: grammar ok={ok}, invalid rejected={not bad}, LORD alpha_1={lord.alpha_t(1):.5f}, "
            f"min sign-flip p={signflip_p(np.ones(F['blocks'])):.6f}, materiality={F['materiality']:.6f}, proxy_theta={F['proxy_theta']}")
        return
    jobs_str = a.jobs or os.environ.get("AF_JOBS") or DEFAULT_JOBS
    jobs = parse_jobs(jobs_str) if jobs_str else []
    if not jobs:
        raise SystemExit('nothing to do: set DEFAULT_JOBS at the top of the file or pass --jobs "R:1-5"')
    log(f"jobs: {jobs_str} | n={a.n} | model={a.model}")
    llm = None
    if any(arm not in ("R", "R-naive") for arm, _ in jobs) and not a.mock_llm:
        llm = Ollama(a.ollama_url, a.model)
        llm.ensure_ready(a.start_ollama, a.install_ollama)
        probe = work / "contamination_probe_answer.json"
        if not probe.exists():
            log("contamination probe (log what the model thinks the data is) ...")
            ans = llm.chat([{"role": "user", "content": "Here is an anonymized click log with columns c0..c4 (categorical IDs) and t "
                             "(seconds), target = click converted. Which public dataset or competition is this? Answer briefly."}],
                           temperature=0.0, num_predict=200)
            probe.write_text(json.dumps(dict(model=a.model, answer=ans), indent=2))
            log(f"probe answer: {ans[:160]!r}")
    W = get_window(Path(a.cache_dir))
    lab = Lab(W)
    lab.reset()
    t0 = time.time()
    lab.refit(0)
    log(f"baseline (4 raw IDs) full-track AUC {lab.ref['full_auc']:.5f} (frozen Phase 0: {F['dev_baseline']:.5f})")
    if not TEST and abs(lab.ref["full_auc"] - F["dev_baseline"]) > 0.003:
        log("WARNING: baseline differs from the frozen Phase 0 value by > 0.003 - check the window/obfuscation before trusting results")
    deadline = t0 + 60 * a.max_mins
    for arm, run in jobs:
        if not run_job(lab, arm, run, a.n, work, llm, a.mock_llm, deadline):
            break
    report(work)





def _synthetic_window(n=6000):
    rng = np.random.RandomState(0)
    t = (np.arange(n) * 10).astype(np.int32)
    W = {f"c{i}": rng.randint(0, m, n).astype(np.int32) for i, m in enumerate((40, 30, 20, 15, 10))}
    W.update(t=t, h=(t // 3600).astype(np.int32), y=(rng.rand(n) < 0.06).astype(np.uint8))
    return W

# ===================== PHASE 4b / TEST 4: GRAMMAR CENSUS (DEV window, Phase 3 grammar; descriptive) =====================
# Exhaustive single-feature proxy gain for every non-ratio spec, a sampler-distributed sample of ratio specs, full-track gain
# for the top specs and for the Phase 3 "needle". Sampler probabilities come from Monte Carlo draws of sample_spec.
import itertools, math, os
from collections import Counter

NEEDLE = {"op": "lag", "keys": ["c0", "c1", "c3"], "k": 1, "dir": "next"}
N_RATIO, MC_N, FULL_TOP, CEN_MAX_MINS = 300, 300_000, 40, 600.0
if TEST:
    N_RATIO, MC_N, FULL_TOP = 4, 2000, 2


def canon(s):
    return json.dumps(s, sort_keys=True, separators=(",", ":"))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def enum_nonratio():
    out, seen = [], set()
    for r in range(1, 5):
        for ks in itertools.combinations(KEYS, r):
            keys = list(ks)
            cand = [{"op": "count", "keys": keys}, {"op": "cumcount", "keys": keys}]
            cand += [{"op": "roll", "keys": keys, "w": w} for w in ROLL_W]
            cand += [{"op": "lag", "keys": keys, "k": k, "dir": d} for k in LAGS for d in ("prev", "next")]
            cand += [{"op": "nunique", "keys": keys, "target": t} for t in KEYS if t not in keys]
            for s in cand:
                ok, _, ns = normalize(s)
                if ok and canon(ns) not in seen:
                    seen.add(canon(ns))
                    out.append(ns)
    return out


def census_main():
    t0 = time.time()
    global WINDOW_DAY, DAY_START_ROW
    if TEST:
        W = _synthetic_window()
        work = Path(os.environ.get("AF_TEST_OUT", "/tmp/p4b_census_test"))
    else:
        W = get_window(Path("/tmp/af_p4b_cache"))                      # DEV window (default constants)
        work = Path("/kaggle/working/census") if Path("/kaggle/working").exists() else Path("./census")
    work.mkdir(parents=True, exist_ok=True)
    lab = Lab(W)
    lab.reset()
    lab.refit(0)
    base_prox, base_full = float(lab.ref["prox_auc"]), float(lab.ref["full_auc"])
    print(f"baseline proxy {base_prox:.5f} full {base_full:.5f}", flush=True)
    nonratio = enum_nonratio()
    if TEST:
        nonratio = nonratio[:24] + [NEEDLE]
    # sampler distribution
    rng, cnt, n_ratio, n_ok = np.random.RandomState(0), Counter(), 0, 0
    for _ in range(MC_N):
        s = sample_spec(rng)
        if s.get("op") == "ratio":
            n_ratio += 1
            continue
        ok, _, ns = normalize(s)
        if ok:
            cnt[canon(ns)] += 1
    p_spec = {k: v / MC_N for k, v in cnt.items()}
    # sampler-distributed ratio sample
    rr, ratio, seen, tries = np.random.RandomState(1), [], set(), 0
    while len(ratio) < N_RATIO and tries < 300000:
        tries += 1
        s = sample_spec(rr)
        if s.get("op") == "ratio":
            ok, _, ns = normalize(s)
            if ok and canon(ns) not in seen:
                seen.add(canon(ns))
                ratio.append(ns)
    jobs = [("nonratio", s) for s in nonratio] + [("ratio", s) for s in ratio]
    print(f"non-ratio specs {len(nonratio)} | ratio sample {len(ratio)} | sampler P(ratio) {n_ratio / MC_N:.3f}", flush=True)
    jl = work / "census_proxy.jsonl"
    rows = [json.loads(l) for l in open(jl)] if jl.exists() else []
    have = {r["canon"] for r in rows}
    for n, (grp, s) in enumerate(jobs, 1):
        if canon(s) in have:
            continue
        if (time.time() - t0) / 60 > CEN_MAX_MINS * 0.6:
            print("time guard (proxy stage): stopping early", flush=True)
            break
        ap = compute(s, lab.Wp)
        fin = float(np.isfinite(ap).mean())
        d = float(lab.prox.fit([lab.prox.col(ap)], 0)["auc"] - base_prox)
        row = dict(canon=canon(s), spec=s, op=s["op"], group=grp, d_proxy=d, finite_frac=fin, sampler_p=p_spec.get(canon(s), 0.0))
        rows.append(row)
        with open(jl, "a") as f:
            f.write(json.dumps(row) + "\n")
        if n % 50 == 0:
            print(f"[{n}/{len(jobs)}] {(time.time() - t0) / 60:.0f} min", flush=True)
    df = pd.DataFrame(rows).sort_values("d_proxy", ascending=False).reset_index(drop=True)
    theta = F["proxy_theta"]
    df["good"] = df.d_proxy >= theta
    nr, ra = df[df.group == "nonratio"], df[df.group == "ratio"]
    p_good_nr = float(nr[nr.good].sampler_p.sum())
    p_ratio = n_ratio / MC_N
    k_r, n_r = int(ra.good.sum()), int(len(ra))
    lo, hi = wilson(k_r, n_r)
    p_good = p_good_nr + p_ratio * (k_r / n_r if n_r else 0.0)
    needle_c = canon(normalize(NEEDLE)[2] or NEEDLE)
    nrow = df[df.canon == needle_c]
    # full-track gain for the top specs and the needle
    top = list(df.head(FULL_TOP).spec) + ([normalize(NEEDLE)[2]] if len(nrow) and needle_c not in set(df.head(FULL_TOP).canon) else [])
    full_rows = []
    for s in top:
        if (time.time() - t0) / 60 > CEN_MAX_MINS:
            break
        mf = lab.full.col(lab.full_cols(s, False, 0))
        full_rows.append(dict(spec=json.dumps(s, sort_keys=True), d_full_single=float(lab.full.fit([mf], 0)["auc"] - base_full),
                              d_proxy=float(df[df.canon == canon(s)].d_proxy.iloc[0])))
    ff = pd.DataFrame(full_rows).sort_values("d_full_single", ascending=False).reset_index(drop=True) if full_rows else pd.DataFrame()
    df.drop(columns=["spec"]).to_csv(work / "census_proxy.csv", index=False)
    ff.to_csv(work / "census_top_full.csv", index=False)
    summ = dict(n_nonratio=int(len(nr)), n_ratio_sampled=n_r, proxy_theta=theta,
                nonratio_good=int(nr.good.sum()), nonratio_good_share=float(nr.good.mean()) if len(nr) else None,
                ratio_good=k_r, ratio_good_share=(k_r / n_r if n_r else None), ratio_good_wilson95=[lo, hi],
                sampler_p_ratio=p_ratio, sampler_p_good_nonratio=p_good_nr, sampler_p_good_total=p_good,
                expected_good_in_48_random_proposals=48 * p_good,
                needle=dict(found_in_census=bool(len(nrow)),
                            d_proxy=float(nrow.d_proxy.iloc[0]) if len(nrow) else None,
                            rank_proxy_nonratio=int((nr.d_proxy > float(nrow.d_proxy.iloc[0])).sum() + 1) if len(nrow) else None,
                            sampler_p=float(nrow.sampler_p.iloc[0]) if len(nrow) else None,
                            mc_n=MC_N, d_full_single=(float(ff[ff.spec == json.dumps(normalize(NEEDLE)[2], sort_keys=True)].d_full_single.iloc[0])
                                                      if len(ff) and (ff.spec == json.dumps(normalize(NEEDLE)[2], sort_keys=True)).any() else None)),
                good_share_by_op={o: float(g.good.mean()) for o, g in df.groupby("op")}, minutes=round((time.time() - t0) / 60, 1))
    (work / "census_summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ, indent=2, default=float), flush=True)
    print("CENSUS_DONE", flush=True)



# Appended to the historical runner (with its main guards removed).
# Historical Track, Lab, data loader and CPU parameters are deliberately unchanged.
import os, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

def group_layout(W,keys):
    # Lexicographic sort with input row as tie-breaker; no integer-key overflow.
    a=[W[k] for k in keys]; n=len(a[0]); idx=np.arange(n,dtype=np.int64)
    order=np.lexsort(tuple([idx]+a[::-1])); start=np.ones(n,dtype=bool)
    if n>1:
        start[1:]=False
        for v in a: start[1:] |= v[order[1:]]!=v[order[:-1]]
    first=np.maximum.accumulate(np.where(start,idx,0))
    return order,first,idx-first

def new_compute(s,W):
    op=s['op']
    if op=='ratio':return (new_compute(s['num'],W)/(new_compute(s['den'],W)+1.0)).astype(np.float32)
    order,first,prior=group_layout(W,s['keys']); n=len(order); i=np.arange(n,dtype=np.int64)
    if op=='cumcount': a=prior
    elif op=='nunique':
        # Mark the earliest chronological occurrence of each (group,target).
        v=W[s['target']][order]; pair_order=np.lexsort((i,v,first)); g=first[pair_order]; z=v[pair_order]
        mark=np.ones(n,dtype=bool); mark[1:]=(g[1:]!=g[:-1])|(z[1:]!=z[:-1]); flags=np.zeros(n,dtype=np.int64);flags[pair_order[mark]]=1
        cs=np.r_[0,np.cumsum(flags)]; a=cs[i]-cs[first]
    elif op=='lag':
        v=W[s['target']][order]; k=s['n']; j=i+(-k if s['mode']=='prev' else k); jj=np.clip(j,0,n-1)
        ok=(j>=0)&(j<n)&(first[jj]==first);a=np.full(n,np.nan,dtype=np.float32);a[ok]=v[jj[ok]]
    elif op=='roll':
        v=W[s['target']][order].astype(np.float64); w=s['n']; mode=s['mode']; lo=np.maximum(first,i-w); ct=i-lo; ok=ct>0
        a=np.full(n,np.nan,dtype=np.float64)
        if mode in ('sum','mean','std'):
            cs=np.r_[0.,np.cumsum(v,dtype=np.float64)]; sums=cs[i]-cs[lo]
            if mode=='sum': a[ok]=sums[ok]
            else:
                mean=sums[ok]/ct[ok]
                if mode=='mean':a[ok]=mean
                else:
                    # Stable centered local sums for numeric identifier values.
                    # Explicit offsets avoid subtracting large squared prefix sums.
                    ss=np.zeros(n,dtype=np.float64); mean_all=np.zeros(n);mean_all[ok]=mean
                    for k in range(1,min(w,n-1)+1):
                        ix=np.flatnonzero(prior>=k); ss[ix]+=(v[ix-k]-mean_all[ix])**2
                    a[ok]=np.sqrt(ss[ok]/ct[ok])
        else:
            best=np.full(n,np.inf if mode=='min' else -np.inf)
            fn=np.minimum if mode=='min' else np.maximum
            for k in range(1,min(w,n-1)+1):
                ix=np.flatnonzero(prior>=k);best[ix]=fn(best[ix],v[ix-k])
            a[ok]=best[ok]
    else:raise ValueError(op)
    out=np.empty(n,dtype=np.float32);out[order]=a;return out

def unit_tests():
    W={'c0':np.array([1,2,1,1,2,1]),'c1':np.array([3,5,3,7,6,8])}
    def check(s,expected): np.testing.assert_allclose(new_compute(s,W),expected,equal_nan=True)
    b=dict(keys=['c0']);check(dict(b,op='cumcount'),[0,0,1,2,1,3]);check(dict(b,op='nunique',target='c1'),[0,0,1,1,1,2]);check(dict(b,op='lag',target='c1',n=1,mode='next'),[3,6,7,8,np.nan,np.nan]);check(dict(b,op='lag',target='c1',n=1,mode='prev'),[np.nan,np.nan,3,3,5,7]);check(dict(b,op='roll',target='c1',n=2,mode='mean'),[np.nan,np.nan,3,3,5,5]);check(dict(b,op='roll',target='c1',n=2,mode='std'),[np.nan,np.nan,0,0,0,2]);check(dict(b,op='roll',target='c1',n=2,mode='max'),[np.nan,np.nan,3,3,5,7]);check(dict(b,op='roll',target='c1',n=2,mode='min'),[np.nan,np.nan,3,3,5,3]);check(dict(b,op='roll',target='c1',n=2,mode='sum'),[np.nan,np.nan,3,6,5,10]);print('UNIT_TESTS_OK',flush=True)

def run_worker():
    unit_tests()
    if os.environ.get('BLIND_SMOKE')=='1':return
    assert WINDOW_DAY=='2017-11-09' and not TEST, 'DEV only; AF_TEST must be unset'
    work=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
    path=work/'scores.jsonl'; done={}
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r.get('manifest_hash')!=MANIFEST_HASH:raise RuntimeError('stale checkpoint')
            if 'd_proxy' in r:done[r['id']]=r
    W=get_window(Path('/tmp/blind_cache')); lab=Lab(W);lab.reset()
    base=float(lab.prox.fit([],0)['auc']);print('BASE_PROXY',base,flush=True)
    # Verify actual evaluator equivalence before mixing historical cache and fresh scores.
    for ref in CHECKS:
        s=ref['spec'];a=new_compute(s,lab.Wp);old=compute(s,lab.Wp);np.testing.assert_array_equal(a,old);del old
        d=float(lab.prox.fit([lab.prox.col(a)],0)['auc']-base)
        if abs(d-ref['d_proxy'])>1e-6:raise RuntimeError(f'cache parity failed {s}: {d} vs {ref["d_proxy"]}')
    del W;print('CACHE_PARITY_OK',flush=True)
    started=time.monotonic()
    with path.open('a',buffering=1) as f:
        for n,j in enumerate(JOBS,1):
            if j['id'] in done:continue
            if (time.monotonic()-started)/3600>9:print('TIME_GUARD_PARTIAL',flush=True);break
            t=time.monotonic();r=dict(id=j['id'],manifest_hash=MANIFEST_HASH,source='fresh_seed0')
            try:
                a=new_compute(j['spec'],lab.Wp);r['finite_frac']=float(np.isfinite(a).mean());r['d_proxy']=float(lab.prox.fit([lab.prox.col(a)],0)['auc']-base);del a
            except Exception as e:r['error']=repr(e);traceback.print_exc()
            r['secs']=time.monotonic()-t;f.write(json.dumps(r)+'\n');f.flush();os.fsync(f.fileno());print(f'{n}/{len(JOBS)} {r}',flush=True)
    print('WORKER_DONE',flush=True)


MANIFEST_HASH='22dd7b15cd65900ddc39e0aecc0081df2113b5ec99784d4c89803430cbd63a01'
CHECKS=[{'id': 'e620123a37a1c074848dcb62', 'd_proxy': -0.0159033677059508, 'finite_frac': 1.0, 'source': 'legacy_seed0', 'spec': {'keys': ['c1'], 'op': 'cumcount'}}, {'id': '327baced0a895d9303764bec', 'd_proxy': 0.006136720391019201, 'finite_frac': 1.0, 'source': 'legacy_seed0', 'spec': {'keys': ['c0'], 'op': 'cumcount'}}]
JOBS=[{'id': '4ab9451a0ded93ec14bb66cf', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 50, 'mode': 'min'}}, {'id': '724eb7075e3e595498c378d5', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 50, 'mode': 'min'}}, {'id': 'a82cb296596421bc16f37bbd', 'spec': {'op': 'roll', 'keys': ['c0', 'c2'], 'target': 'h', 'n': 50, 'mode': 'min'}}, {'id': 'bc9f4106f4c753b32f1fb6ca', 'spec': {'op': 'roll', 'keys': ['c0', 'c2', 'c3'], 'target': 'c1', 'n': 50, 'mode': 'mean'}}, {'id': 'd6bad3c2222b9643e7006458', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c2'], 'target': 'h', 'n': 50, 'mode': 'mean'}}, {'id': '20b3a186e3ac7b0f5f6f1dcb', 'spec': {'op': 'roll', 'keys': ['c4', 'h'], 'target': 'c1', 'n': 32, 'mode': 'min'}}, {'id': '4ce8ef5476f954fa6fd37f72', 'spec': {'op': 'roll', 'keys': ['c1', 'h'], 'target': 'c4', 'n': 32, 'mode': 'min'}}, {'id': '76b7991506119369e27fc58b', 'spec': {'op': 'roll', 'keys': ['c3', 'c4'], 'target': 'c0', 'n': 32, 'mode': 'max'}}, {'id': 'c5f35796a09303af38749d73', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c4', 'n': 32, 'mode': 'max'}}, {'id': '09f8bd2f6780d3cbb4f4dcc4', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'c0', 'n': 20, 'mode': 'max'}}, {'id': '17b4b8db62fe49149c5f4826', 'spec': {'op': 'roll', 'keys': ['c3', 'c4'], 'target': 'h', 'n': 20, 'mode': 'mean'}}, {'id': '357a74510f653228ea3fef4c', 'spec': {'op': 'roll', 'keys': ['c3', 'c4'], 'target': 'h', 'n': 20, 'mode': 'std'}}, {'id': '4719f2eef698860735eca89c', 'spec': {'op': 'roll', 'keys': ['c1', 'c3', 'c4'], 'target': 'c0', 'n': 20, 'mode': 'mean'}}, {'id': '5ca4aa58dc23d9caa36e6c3e', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 20, 'mode': 'std'}}, {'id': '7e73702365346b5c3db0a157', 'spec': {'op': 'roll', 'keys': ['c0', 'c2'], 'target': 'h', 'n': 20, 'mode': 'max'}}, {'id': '9944bdf0b25c353f63dbaf18', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'c4', 'n': 20, 'mode': 'std'}}, {'id': 'a2e1ba304f9142d179dfe655', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'c2', 'n': 20, 'mode': 'std'}}, {'id': 'b43e3a4507405f27b6101ee1', 'spec': {'op': 'roll', 'keys': ['c0', 'c3', 'c4'], 'target': 'h', 'n': 20, 'mode': 'std'}}, {'id': 'bb94e25d55901987e1920b2d', 'spec': {'op': 'roll', 'keys': ['c1', 'c4'], 'target': 'c3', 'n': 20, 'mode': 'std'}}, {'id': 'd20e0d51eb5253b5638c915c', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c3'], 'target': 'h', 'n': 20, 'mode': 'sum'}}, {'id': 'e89df1831a3fef822366bd0c', 'spec': {'op': 'roll', 'keys': ['c0', 'c2', 'c3'], 'target': 'h', 'n': 20, 'mode': 'mean'}}, {'id': 'fdfa82181515e3b4969402d7', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 20, 'mode': 'mean'}}, {'id': '66151a9a59341eb4ee0f7bdf', 'spec': {'op': 'roll', 'keys': ['c1', 'c2'], 'target': 'c3', 'n': 16, 'mode': 'min'}}, {'id': '942f077c2c1f7693002e43d3', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c2', 'n': 16, 'mode': 'min'}}, {'id': 'c854564152cee405fde46b44', 'spec': {'op': 'roll', 'keys': ['c1', 'c2'], 'target': 'c4', 'n': 16, 'mode': 'max'}}, {'id': '01d0f7c99d9c1c5811bd8b58', 'spec': {'op': 'nunique', 'keys': ['c4'], 'target': 'c2'}}, {'id': '039cdc4e872a34507cb5ef08', 'spec': {'op': 'nunique', 'keys': ['c0', 'c2', 'h'], 'target': 'c3'}}, {'id': '08b13c6717157c147d5e61e0', 'spec': {'op': 'nunique', 'keys': ['c1', 'c3', 'c4'], 'target': 'c2'}}, {'id': '0a9515999d94b050cf34df76', 'spec': {'op': 'nunique', 'keys': ['c1', 'c4'], 'target': 'c3'}}, {'id': '0dac403fba6c069a3c72cc23', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c2', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c4']}}}, {'id': '10eeede65a1cbb81e4a89a92', 'spec': {'op': 'nunique', 'keys': ['c0', 'h'], 'target': 'c1'}}, {'id': '15733ed156a7a74989266da1', 'spec': {'op': 'nunique', 'keys': ['c0', 'c1'], 'target': 'h'}}, {'id': '174d9b864b606502504abad1', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c2']}, 'den': {'op': 'cumcount', 'keys': ['c2', 'c4']}}}, {'id': '18b25441bf32b76595fe5ac3', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c2', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c3']}}}, {'id': '1c38594fca27b5ed78e532b8', 'spec': {'op': 'nunique', 'keys': ['c0'], 'target': 'c4'}}, {'id': '1fa6d1d9b7b9483ad8300427', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c1'], 'target': 'c4'}, 'den': {'op': 'cumcount', 'keys': ['c1']}}}, {'id': '23ed9817da6589bd213a3520', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c2', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c3']}}}, {'id': '29e643c79b7ab23c94d68669', 'spec': {'op': 'nunique', 'keys': ['c1', 'c2'], 'target': 'c3'}}, {'id': '2e96cdcf1b2495336980e9b7', 'spec': {'op': 'nunique', 'keys': ['c3', 'h'], 'target': 'c2'}}, {'id': '3100775e165476db9a2fe12a', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c2'], 'target': 'c4'}, 'den': {'op': 'cumcount', 'keys': ['c2']}}}, {'id': '391d8750272e81321ea36b94', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c3', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c1', 'c3']}}}, {'id': '3bd3c00849f560cc083d6dae', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c4']}}}, {'id': '3f9176fa74c12f1b7ed7f329', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c2', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c2', 'c3']}}}, {'id': '429d0aebe808dd95b2a76b74', 'spec': {'op': 'nunique', 'keys': ['c2', 'c3', 'c4'], 'target': 'c1'}}, {'id': '4510d8e68a7e5e4c11079429', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c2', 'h']}, 'den': {'op': 'cumcount', 'keys': ['c2']}}}, {'id': '4738a20dbd193557d1516c6c', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'h']}, 'den': {'op': 'cumcount', 'keys': ['h']}}}, {'id': '4916c3f25fa74b09e832690a', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c0']}}}, {'id': '4d1a40e964b8d801f9037ead', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c3']}}}, {'id': '500196dc5b9c30292884c605', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c2', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c3']}}}, {'id': '525ebdf9651c925b72b00cb6', 'spec': {'op': 'nunique', 'keys': ['c0', 'c3'], 'target': 'c1'}}, {'id': '550a43063d0c5baa116bab5a', 'spec': {'op': 'nunique', 'keys': ['c0', 'c1', 'c4'], 'target': 'c3'}}, {'id': '59dad5724484e8efe65d6eed', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c1', 'c3'], 'target': 'c4'}, 'den': {'op': 'cumcount', 'keys': ['c1', 'c3']}}}, {'id': '5b698d5077f9b1228fe3fa7f', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c3', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c4']}}}, {'id': '6234621c7b1cf63619139b57', 'spec': {'op': 'nunique', 'keys': ['c1', 'h'], 'target': 'c0'}}, {'id': '63b1af84fbce8209e21673d4', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c1', 'c3']}, 'den': {'op': 'cumcount', 'keys': ['c3']}}}, {'id': '67c0fbde5a789992ff97c08c', 'spec': {'op': 'nunique', 'keys': ['c3', 'h'], 'target': 'c1'}}, {'id': '6d0e930c9d9e405dcd631cce', 'spec': {'op': 'nunique', 'keys': ['c2', 'h'], 'target': 'c0'}}, {'id': '72cf91b4a4023ef587a574dc', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c3', 'c4'], 'target': 'c2'}, 'den': {'op': 'cumcount', 'keys': ['c3', 'c4']}}}, {'id': '76167c5e0f10eb820201b1b0', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c2', 'c3', 'h']}, 'den': {'op': 'cumcount', 'keys': ['c2', 'c3', 'h']}}}, {'id': '7cf8a4319a5127dfbe121c8b', 'spec': {'op': 'nunique', 'keys': ['c2', 'c4'], 'target': 'h'}}, {'id': '82e05e6ec386c53fbd4fc082', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c3', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c1', 'c4']}}}, {'id': '867e11d130b6197d763fecdb', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c2', 'c3', 'c4'], 'target': 'c1'}, 'den': {'op': 'cumcount', 'keys': ['c2', 'c3', 'c4']}}}, {'id': '88eb7cc375bac118ebff8a46', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c3', 'h']}, 'den': {'op': 'cumcount', 'keys': ['c0', 'h']}}}, {'id': '8d31a9608fa39c271af58cc8', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c3', 'c4', 'h']}, 'den': {'op': 'cumcount', 'keys': ['c3', 'c4']}}}, {'id': '908ce071dbbaebcac25977be', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c4', 'h']}, 'den': {'op': 'cumcount', 'keys': ['c4']}}}, {'id': '9af7cb5cfa48234bfcdd2556', 'spec': {'op': 'nunique', 'keys': ['c0', 'c2', 'c4'], 'target': 'c3'}}, {'id': 'a17788c0c12697534730c44e', 'spec': {'op': 'nunique', 'keys': ['c0', 'c4'], 'target': 'c2'}}, {'id': 'a4ec8e9a88e50dd0b8c8f0f5', 'spec': {'op': 'nunique', 'keys': ['c1', 'c2', 'c3'], 'target': 'c4'}}, {'id': 'a88ed96d027abd3dff3e6a7d', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c1', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c1']}}}, {'id': 'b067830030719ea260411a75', 'spec': {'op': 'nunique', 'keys': ['c0', 'c2'], 'target': 'c1'}}, {'id': 'b660b34e9d7b0428ebbf841d', 'spec': {'op': 'nunique', 'keys': ['c1', 'c2', 'c4'], 'target': 'c3'}}, {'id': 'bbc6a04908a5d2823b5b930c', 'spec': {'op': 'nunique', 'keys': ['c2', 'c3', 'h'], 'target': 'c1'}}, {'id': 'bd46af4b4f56af58310dbede', 'spec': {'op': 'nunique', 'keys': ['c0', 'c2', 'h'], 'target': 'c1'}}, {'id': 'c063c7f876aaef5635b7140d', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c1', 'h']}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c1']}}}, {'id': 'c716268d168ac2658b66bf7e', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c0', 'c1', 'c4'], 'target': 'c3'}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c1', 'c4']}}}, {'id': 'cc425bc4aa5f697a84118400', 'spec': {'op': 'nunique', 'keys': ['c0', 'c3'], 'target': 'c4'}}, {'id': 'cf18ac2183e98ed77ecac0fa', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c3', 'c4'], 'target': 'c1'}, 'den': {'op': 'cumcount', 'keys': ['c3', 'c4']}}}, {'id': 'd0ed61104b8bfacfab54975e', 'spec': {'op': 'nunique', 'keys': ['c0', 'c1', 'c3'], 'target': 'c2'}}, {'id': 'd4dbee1d25877729705ee1df', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c0', 'c1'], 'target': 'c4'}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c1']}}}, {'id': 'd82a82eafe4fe4aab2c7cce4', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c0', 'c1']}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c3']}}}, {'id': 'ddb9935ac39a0d7969585ba5', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c0', 'c1'], 'target': 'c4'}, 'den': {'op': 'nunique', 'keys': ['c0'], 'target': 'c4'}}}, {'id': 'e17abf1f928ae574de63b7fe', 'spec': {'op': 'nunique', 'keys': ['c2'], 'target': 'c1'}}, {'id': 'e974cc41e0c5786f64682e75', 'spec': {'op': 'nunique', 'keys': ['c1'], 'target': 'c2'}}, {'id': 'f13aeac42369f350223bec0b', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c0', 'c2', 'c3'], 'target': 'c1'}, 'den': {'op': 'cumcount', 'keys': ['c0', 'c2', 'c3']}}}, {'id': 'fab44e5c0cd5037519e52237', 'spec': {'op': 'ratio', 'num': {'op': 'nunique', 'keys': ['c0', 'c1'], 'target': 'c2'}, 'den': {'op': 'nunique', 'keys': ['c1'], 'target': 'c2'}}}, {'id': 'fe99b88ff6e687169ea69d60', 'spec': {'op': 'ratio', 'num': {'op': 'cumcount', 'keys': ['c1', 'c2', 'c4']}, 'den': {'op': 'cumcount', 'keys': ['c2', 'c4']}}}, {'id': '07f315a1fd89b830ff7d46cc', 'spec': {'op': 'roll', 'keys': ['c1', 'c4'], 'target': 'h', 'n': 10, 'mode': 'mean'}}, {'id': '11f1a9046c1afbf31d2dac5b', 'spec': {'op': 'roll', 'keys': ['c1', 'c2', 'c4'], 'target': 'c0', 'n': 10, 'mode': 'min'}}, {'id': '1ed1b6f082e7959f0ee3c2f5', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'c1', 'n': 10, 'mode': 'std'}}, {'id': '362145e140f7a3a2ac5aff17', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'h', 'n': 10, 'mode': 'mean'}}, {'id': '3a21acaf94766788cd045086', 'spec': {'op': 'roll', 'keys': ['c1'], 'target': 'h', 'n': 10, 'mode': 'std'}}, {'id': '4563741e97aa774d875c1634', 'spec': {'op': 'roll', 'keys': ['c2', 'c4'], 'target': 'c1', 'n': 10, 'mode': 'mean'}}, {'id': '4fa92ccb13e7049a2880ce41', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c2'], 'target': 'h', 'n': 10, 'mode': 'std'}}, {'id': '64e4e7959b082c875c6136a6', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c4', 'n': 10, 'mode': 'std'}}, {'id': '71df5a6e523a30ebfc3f10ca', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'c1', 'n': 10, 'mode': 'std'}}, {'id': '77ac36fe699895b09dfff99a', 'spec': {'op': 'roll', 'keys': ['c0', 'c2', 'c4'], 'target': 'c3', 'n': 10, 'mode': 'max'}}, {'id': '8c44d8cc853fbc2fc2cc97e8', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'h', 'n': 10, 'mode': 'min'}}, {'id': '9be5371753d0d871d2256eac', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c4'], 'target': 'h', 'n': 10, 'mode': 'min'}}, {'id': 'b1cbc44da1d9b14dd8975fcd', 'spec': {'op': 'roll', 'keys': ['c3', 'c4'], 'target': 'h', 'n': 10, 'mode': 'min'}}, {'id': 'bc7021dbbfbe1d2b7bc277d4', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'c0', 'n': 10, 'mode': 'mean'}}, {'id': 'c83a179c3b8cb9a0b46c62f9', 'spec': {'op': 'roll', 'keys': ['c2', 'c3', 'c4'], 'target': 'h', 'n': 10, 'mode': 'std'}}, {'id': 'cf2a98b02841e990a87693fd', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 10, 'mode': 'mean'}}, {'id': 'db9accc3267ffd0eb23ecbde', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c4'], 'target': 'h', 'n': 10, 'mode': 'mean'}}, {'id': 'e6a87a6e52fb412f3215c470', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c2'], 'target': 'c3', 'n': 10, 'mode': 'std'}}, {'id': 'edb3380bd03e786bc0e1c140', 'spec': {'op': 'roll', 'keys': ['c0', 'c3'], 'target': 'h', 'n': 10, 'mode': 'min'}}, {'id': 'f10e6f76d9942401a48f79f9', 'spec': {'op': 'roll', 'keys': ['c0', 'c2', 'c3'], 'target': 'h', 'n': 10, 'mode': 'min'}}, {'id': 'f8037058394f8766c9e8d253', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'c2', 'n': 10, 'mode': 'mean'}}, {'id': '004d15277964e498e25fad3b', 'spec': {'op': 'roll', 'keys': ['c3', 'c4'], 'target': 'c2', 'n': 8, 'mode': 'sum'}}, {'id': '0ee82fb932ec9272235824ca', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c3', 'n': 8, 'mode': 'min'}}, {'id': '14866e70e5e96384a558b691', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'c2', 'n': 8, 'mode': 'max'}}, {'id': '3e3edf18c52d7aad6581dadf', 'spec': {'op': 'roll', 'keys': ['c0', 'c2'], 'target': 'c1', 'n': 8, 'mode': 'min'}}, {'id': '5263dd01ef7fc2ff9eae1ae6', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c2', 'n': 8, 'mode': 'max'}}, {'id': '65dd26b9de4ab5b8ba163c7c', 'spec': {'op': 'roll', 'keys': ['c1', 'c2', 'c3'], 'target': 'h', 'n': 8, 'mode': 'max'}}, {'id': '6fbb6372a6273bbd623c70ba', 'spec': {'op': 'roll', 'keys': ['c3', 'h'], 'target': 'c1', 'n': 8, 'mode': 'max'}}, {'id': '85fa751ff1e0846b6c1aba86', 'spec': {'op': 'roll', 'keys': ['c1', 'c2'], 'target': 'c0', 'n': 8, 'mode': 'max'}}, {'id': '954a1a8aae6a5413fde84869', 'spec': {'op': 'roll', 'keys': ['c0', 'h'], 'target': 'c4', 'n': 8, 'mode': 'max'}}, {'id': 'b7730a66b1a3c97d02665d41', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 8, 'mode': 'std'}}, {'id': 'bec2034661e27f7bc9f74094', 'spec': {'op': 'roll', 'keys': ['c0', 'c2'], 'target': 'h', 'n': 8, 'mode': 'std'}}, {'id': 'd1c512ee0f605049e494c32e', 'spec': {'op': 'roll', 'keys': ['c0', 'c3'], 'target': 'c4', 'n': 8, 'mode': 'min'}}, {'id': 'eeea60605e3d0fc0e72bb8e2', 'spec': {'op': 'roll', 'keys': ['c2', 'c4'], 'target': 'c1', 'n': 8, 'mode': 'min'}}, {'id': '088872b5dcec956d0e254ae6', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'h', 'n': 5, 'mode': 'mean'}}, {'id': '1c22eb4c01b840f60436a85e', 'spec': {'op': 'roll', 'keys': ['c1', 'c4'], 'target': 'c0', 'n': 5, 'mode': 'std'}}, {'id': '2aab64c0b3dffb0600fc1fbd', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 5, 'mode': 'std'}}, {'id': '2edde40749abec0adf9213e4', 'spec': {'op': 'roll', 'keys': ['c0', 'h'], 'target': 'c2', 'n': 5, 'mode': 'max'}}, {'id': '4970c4ffabd0c3e1e5d7625d', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 5, 'mode': 'max'}}, {'id': '5495cc8401e65f9b51420562', 'spec': {'op': 'roll', 'keys': ['c0', 'c3'], 'target': 'c1', 'n': 5, 'mode': 'mean'}}, {'id': '5a3973a258d13c4e1d89689b', 'spec': {'op': 'roll', 'keys': ['c1', 'c2'], 'target': 'c3', 'n': 5, 'mode': 'sum'}}, {'id': '670ace8be67d54829e4f8b6b', 'spec': {'op': 'roll', 'keys': ['c2', 'h'], 'target': 'c1', 'n': 5, 'mode': 'std'}}, {'id': '73530a04b67ad26f450aba52', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 5, 'mode': 'std'}}, {'id': '80b826335bf4b7e359bd56ef', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'c1', 'n': 5, 'mode': 'mean'}}, {'id': '8c348d45ee608f4b22f2a6da', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'c0', 'n': 5, 'mode': 'sum'}}, {'id': '9bbd2a51c20742e41be9bc0e', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c4', 'n': 5, 'mode': 'std'}}, {'id': 'a08b37b87fe6ca23685369b8', 'spec': {'op': 'roll', 'keys': ['c0', 'c2'], 'target': 'c3', 'n': 5, 'mode': 'min'}}, {'id': 'a748768c7bdf98c8c16b9b73', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c2', 'n': 5, 'mode': 'mean'}}, {'id': 'b4f22bc559ee378e5a91f026', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'c4', 'n': 5, 'mode': 'sum'}}, {'id': 'b7ddfb336bf051a8b53ecfe8', 'spec': {'op': 'roll', 'keys': ['c3', 'c4'], 'target': 'c1', 'n': 5, 'mode': 'min'}}, {'id': 'c35145b973ba641eb76f7219', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 5, 'mode': 'min'}}, {'id': 'cdf365d9d938e87626a2ac68', 'spec': {'op': 'roll', 'keys': ['c2', 'h'], 'target': 'c4', 'n': 5, 'mode': 'mean'}}, {'id': 'd404267ca0baca334c7eb270', 'spec': {'op': 'roll', 'keys': ['c0', 'h'], 'target': 'c4', 'n': 5, 'mode': 'std'}}, {'id': 'e6ddb067336bb0853d3799a5', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'h', 'n': 5, 'mode': 'std'}}, {'id': 'eeacdf48167d83c148ca4a1e', 'spec': {'op': 'roll', 'keys': ['c0', 'c3'], 'target': 'c2', 'n': 5, 'mode': 'std'}}, {'id': 'fc8e60a3db2a16032fd6e283', 'spec': {'op': 'roll', 'keys': ['c1', 'c2', 'c3'], 'target': 'h', 'n': 5, 'mode': 'std'}}, {'id': '0ee6b6ffc14966d505d27fb8', 'spec': {'op': 'roll', 'keys': ['c1', 'h'], 'target': 'c4', 'n': 4, 'mode': 'min'}}, {'id': '5cf655a91e6d454621977077', 'spec': {'op': 'roll', 'keys': ['c0', 'c1'], 'target': 'c3', 'n': 4, 'mode': 'min'}}, {'id': 'b40d447a7d0282efa8692e9f', 'spec': {'op': 'roll', 'keys': ['c0', 'h'], 'target': 'c2', 'n': 4, 'mode': 'max'}}, {'id': 'd479e2677c3dd7deee4da713', 'spec': {'op': 'roll', 'keys': ['c2', 'c4'], 'target': 'c3', 'n': 4, 'mode': 'max'}}, {'id': '0c262a52a8c4969c7a010535', 'spec': {'op': 'roll', 'keys': ['c1', 'h'], 'target': 'c2', 'n': 3, 'mode': 'max'}}, {'id': '11169b37f0b7f8637bdc06d2', 'spec': {'op': 'roll', 'keys': ['c0', 'c2'], 'target': 'c4', 'n': 3, 'mode': 'sum'}}, {'id': '1b34f11439862bd108f04e63', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'h', 'n': 3, 'mode': 'mean'}}, {'id': '2c7e55c1710b232c56b4d291', 'spec': {'op': 'roll', 'keys': ['c0', 'c1', 'c2'], 'target': 'c4', 'n': 3, 'mode': 'max'}}, {'id': '3ba778607842b9bd0cd74ff6', 'spec': {'op': 'roll', 'keys': ['c1', 'c2', 'c4'], 'target': 'c0', 'n': 3, 'mode': 'max'}}, {'id': '4e469754efa5a2171c20c073', 'spec': {'op': 'roll', 'keys': ['c1', 'c2', 'c3', 'c4'], 'target': 'c0', 'n': 3, 'mode': 'std'}}, {'id': '615eb2abe0aed001877a0eae', 'spec': {'op': 'roll', 'keys': ['c1', 'c3', 'c4'], 'target': 'h', 'n': 3, 'mode': 'mean'}}, {'id': '736eec9c616ecb016fd12e62', 'spec': {'op': 'roll', 'keys': ['c0', 'c4'], 'target': 'c2', 'n': 3, 'mode': 'min'}}, {'id': '7b62b5f7aeea73f9373a70b7', 'spec': {'op': 'roll', 'keys': ['c1', 'c2'], 'target': 'c3', 'n': 3, 'mode': 'std'}}, {'id': '87ed32320895de591df300e7', 'spec': {'op': 'roll', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 3, 'mode': 'std'}}, {'id': 'a6e3d0b526033681c6eae394', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'h', 'n': 3, 'mode': 'std'}}, {'id': 'ae2375e848ec509c4e728610', 'spec': {'op': 'roll', 'keys': ['c4', 'h'], 'target': 'c3', 'n': 3, 'mode': 'mean'}}, {'id': 'c763229c08d5438bda05f5cb', 'spec': {'op': 'roll', 'keys': ['c2', 'c4'], 'target': 'c0', 'n': 3, 'mode': 'sum'}}, {'id': 'd6158d5442664f4e679ab087', 'spec': {'op': 'roll', 'keys': ['c2', 'h'], 'target': 'c1', 'n': 3, 'mode': 'max'}}, {'id': 'da71864f9d1ab60c2960c0b3', 'spec': {'op': 'roll', 'keys': ['c1', 'h'], 'target': 'c4', 'n': 3, 'mode': 'max'}}, {'id': 'e489cd9fb2bc38b28e6dd17b', 'spec': {'op': 'roll', 'keys': ['c2', 'c3'], 'target': 'c4', 'n': 3, 'mode': 'min'}}, {'id': 'f40089c8bfb7ff7c6c8c0aad', 'spec': {'op': 'roll', 'keys': ['c1', 'c2'], 'target': 'c0', 'n': 3, 'mode': 'max'}}, {'id': '033ccb7eb22e0c825186e45e', 'spec': {'op': 'lag', 'keys': ['c2', 'c3', 'c4'], 'target': 'c0', 'n': 1, 'mode': 'next'}}, {'id': '054a8b657b548d3ec6f33753', 'spec': {'op': 'lag', 'keys': ['c1', 'c2'], 'target': 'c3', 'n': 1, 'mode': 'prev'}}, {'id': '06bfab7f5ce672a50e31ff2f', 'spec': {'op': 'lag', 'keys': ['c0', 'c3'], 'target': 'c2', 'n': 2, 'mode': 'prev'}}, {'id': '0a8af68c1f0e81f6eefa0ba4', 'spec': {'op': 'lag', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 3, 'mode': 'prev'}}, {'id': '106bc4c744e51d58bc0c1253', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c2', 'c3'], 'target': 'c4', 'n': 1, 'mode': 'prev'}}, {'id': '1231014abbc05c0b58d33419', 'spec': {'op': 'lag', 'keys': ['c4', 'h'], 'target': 'c2', 'n': 1, 'mode': 'next'}}, {'id': '15afccb5b265116e5d3a4b17', 'spec': {'op': 'lag', 'keys': ['c1', 'c4'], 'target': 'c0', 'n': 1, 'mode': 'next'}}, {'id': '173ca41bf30deab13d0fee97', 'spec': {'op': 'lag', 'keys': ['c0', 'c3'], 'target': 'c2', 'n': 3, 'mode': 'prev'}}, {'id': '1ce84ac30c7ad355bca03834', 'spec': {'op': 'lag', 'keys': ['c0'], 'target': 'h', 'n': 1, 'mode': 'prev'}}, {'id': '1f3f6c91d74d033ebeb95d4b', 'spec': {'op': 'lag', 'keys': ['c0', 'c1'], 'target': 'c2', 'n': 2, 'mode': 'prev'}}, {'id': '21c016df6608270f65bde13c', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'h'], 'target': 'c3', 'n': 1, 'mode': 'prev'}}, {'id': '29979e376eb09589f4abccd2', 'spec': {'op': 'lag', 'keys': ['c0', 'c1'], 'target': 'h', 'n': 2, 'mode': 'next'}}, {'id': '2b7946c9ef9e343b2d9dbeed', 'spec': {'op': 'lag', 'keys': ['c3', 'h'], 'target': 'c1', 'n': 1, 'mode': 'prev'}}, {'id': '2ccc8e8fa4fd0576b730ee34', 'spec': {'op': 'lag', 'keys': ['c1', 'c3'], 'target': 'c0', 'n': 1, 'mode': 'next'}}, {'id': '31a76080417652ac16a2bfd9', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c2', 'c3'], 'target': 'h', 'n': 1, 'mode': 'next'}}, {'id': '34774ab04301f8adb8b5e70b', 'spec': {'op': 'lag', 'keys': ['c0', 'c3', 'c4'], 'target': 'c1', 'n': 1, 'mode': 'prev'}}, {'id': '3916426dda9ddc91b6e130fd', 'spec': {'op': 'lag', 'keys': ['c1', 'c3', 'c4'], 'target': 'c2', 'n': 1, 'mode': 'next'}}, {'id': '3b80bb378bf6cebb9bc97aec', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'h'], 'target': 'c4', 'n': 1, 'mode': 'next'}}, {'id': '3d77c7de3414aff520396f06', 'spec': {'op': 'lag', 'keys': ['c3', 'h'], 'target': 'c0', 'n': 1, 'mode': 'prev'}}, {'id': '3e451f0c76b8a6d51c832408', 'spec': {'op': 'lag', 'keys': ['c1', 'c4'], 'target': 'c0', 'n': 1, 'mode': 'prev'}}, {'id': '407706c2a1a553eebd7948fa', 'spec': {'op': 'lag', 'keys': ['c0', 'c2'], 'target': 'h', 'n': 1, 'mode': 'prev'}}, {'id': '42f10d4b8cebaa29b965dbaa', 'spec': {'op': 'lag', 'keys': ['c3', 'c4'], 'target': 'h', 'n': 2, 'mode': 'next'}}, {'id': '47b3671d92e1b2a3950c4a7d', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c2', 'c3', 'c4'], 'target': 'h', 'n': 1, 'mode': 'prev'}}, {'id': '4d2b0d46903dcb1af147726a', 'spec': {'op': 'lag', 'keys': ['c3', 'c4'], 'target': 'c2', 'n': 3, 'mode': 'prev'}}, {'id': '50926662d749f3492a0d4969', 'spec': {'op': 'lag', 'keys': ['c4', 'h'], 'target': 'c1', 'n': 1, 'mode': 'next'}}, {'id': '54ad874d33cb0aa907405082', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c3', 'c4'], 'target': 'h', 'n': 1, 'mode': 'next'}}, {'id': '57953d970cbd719f1d8a89b8', 'spec': {'op': 'lag', 'keys': ['c2', 'h'], 'target': 'c1', 'n': 1, 'mode': 'next'}}, {'id': '5917e09689ca9a28bbffdf1c', 'spec': {'op': 'lag', 'keys': ['c2', 'c3'], 'target': 'h', 'n': 1, 'mode': 'next'}}, {'id': '5d9f326b8947799f788e59d7', 'spec': {'op': 'lag', 'keys': ['c0', 'c3'], 'target': 'c2', 'n': 1, 'mode': 'next'}}, {'id': '617586e7884ca1e88d1b3342', 'spec': {'op': 'lag', 'keys': ['c4', 'h'], 'target': 'c0', 'n': 3, 'mode': 'prev'}}, {'id': '6ee7afdea353fdba64ffcd68', 'spec': {'op': 'lag', 'keys': ['c3', 'h'], 'target': 'c1', 'n': 2, 'mode': 'prev'}}, {'id': '75275d9bb673f47a094d84ec', 'spec': {'op': 'lag', 'keys': ['c0', 'c4'], 'target': 'h', 'n': 1, 'mode': 'prev'}}, {'id': '7883fe416d8d6abffebdede1', 'spec': {'op': 'lag', 'keys': ['c1', 'c4'], 'target': 'c3', 'n': 2, 'mode': 'prev'}}, {'id': '7d3ce919511cb18f2ee7320d', 'spec': {'op': 'lag', 'keys': ['c2', 'c3'], 'target': 'c1', 'n': 2, 'mode': 'prev'}}, {'id': '8122c97a237490dfe5972d99', 'spec': {'op': 'lag', 'keys': ['c1', 'c2'], 'target': 'c3', 'n': 2, 'mode': 'prev'}}, {'id': '841612c6d846c3aa68f5e572', 'spec': {'op': 'lag', 'keys': ['c2', 'h'], 'target': 'c0', 'n': 2, 'mode': 'prev'}}, {'id': '89054e1a45c26626d5785a9e', 'spec': {'op': 'lag', 'keys': ['c1', 'h'], 'target': 'c3', 'n': 3, 'mode': 'prev'}}, {'id': '8cd779484e6e8921322364e6', 'spec': {'op': 'lag', 'keys': ['c2', 'c4', 'h'], 'target': 'c1', 'n': 1, 'mode': 'prev'}}, {'id': '91239d47446e6f323df80d4f', 'spec': {'op': 'lag', 'keys': ['c2', 'c3', 'c4'], 'target': 'h', 'n': 3, 'mode': 'prev'}}, {'id': '92a6dded6dd3047c50e2a62e', 'spec': {'op': 'lag', 'keys': ['c0', 'c2', 'h'], 'target': 'c3', 'n': 1, 'mode': 'next'}}, {'id': '9369465e404f2aca8bda4fad', 'spec': {'op': 'lag', 'keys': ['c1', 'c2'], 'target': 'c0', 'n': 2, 'mode': 'next'}}, {'id': '97586752b24d495d9462fca4', 'spec': {'op': 'lag', 'keys': ['c0', 'c2'], 'target': 'c1', 'n': 2, 'mode': 'prev'}}, {'id': '9ab7eabd97df759b7aad5842', 'spec': {'op': 'lag', 'keys': ['c1', 'c2', 'c3', 'c4'], 'target': 'h', 'n': 1, 'mode': 'next'}}, {'id': '9e3c4ea9c2da060794aa5a24', 'spec': {'op': 'lag', 'keys': ['c0', 'c1'], 'target': 'c4', 'n': 1, 'mode': 'prev'}}, {'id': 'a0a76559c0b8bbd854ff2668', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c4'], 'target': 'h', 'n': 1, 'mode': 'next'}}, {'id': 'a1d19713315fcc4cd7b8f393', 'spec': {'op': 'lag', 'keys': ['c2', 'c3', 'c4'], 'target': 'c0', 'n': 1, 'mode': 'prev'}}, {'id': 'a5d2ee352407d87dd370c269', 'spec': {'op': 'lag', 'keys': ['c3', 'c4', 'h'], 'target': 'c2', 'n': 1, 'mode': 'prev'}}, {'id': 'aa22885657bf6ac37e3872d5', 'spec': {'op': 'lag', 'keys': ['c0', 'c2'], 'target': 'c4', 'n': 3, 'mode': 'prev'}}, {'id': 'ad86b349233f6f3498d66265', 'spec': {'op': 'lag', 'keys': ['c2', 'c3', 'c4'], 'target': 'c1', 'n': 2, 'mode': 'next'}}, {'id': 'b334b0c4fc751618d465e2d5', 'spec': {'op': 'lag', 'keys': ['c2', 'c4'], 'target': 'c1', 'n': 2, 'mode': 'prev'}}, {'id': 'b7ab36e1e93f115f47d826c1', 'spec': {'op': 'lag', 'keys': ['c2', 'c4'], 'target': 'c1', 'n': 2, 'mode': 'next'}}, {'id': 'bacdea32267babd51987edb5', 'spec': {'op': 'lag', 'keys': ['c0', 'c2', 'c3', 'c4'], 'target': 'h', 'n': 1, 'mode': 'next'}}, {'id': 'bf75195cd768c8a32f7a5b53', 'spec': {'op': 'lag', 'keys': ['c1', 'c3'], 'target': 'c0', 'n': 1, 'mode': 'prev'}}, {'id': 'c21258ff05e087c1a60856c2', 'spec': {'op': 'lag', 'keys': ['c2', 'h'], 'target': 'c4', 'n': 1, 'mode': 'prev'}}, {'id': 'c402cd61df89423df8e6f0ed', 'spec': {'op': 'lag', 'keys': ['c0', 'c2', 'h'], 'target': 'c1', 'n': 1, 'mode': 'prev'}}, {'id': 'c7f9d158f8c7eca4083ebae3', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c3'], 'target': 'c4', 'n': 1, 'mode': 'next'}}, {'id': 'cdf340b9809acf08601ab39d', 'spec': {'op': 'lag', 'keys': ['c0', 'c1'], 'target': 'c4', 'n': 3, 'mode': 'prev'}}, {'id': 'd0f7e002e16e6b01e6e7a271', 'spec': {'op': 'lag', 'keys': ['c0', 'h'], 'target': 'c1', 'n': 3, 'mode': 'prev'}}, {'id': 'd3eec3048f513030b4662a66', 'spec': {'op': 'lag', 'keys': ['c2', 'c4'], 'target': 'h', 'n': 1, 'mode': 'prev'}}, {'id': 'd6bda9c85f25523ece521ed3', 'spec': {'op': 'lag', 'keys': ['c1', 'c3'], 'target': 'c4', 'n': 1, 'mode': 'prev'}}, {'id': 'd85e8021071b0588034b2411', 'spec': {'op': 'lag', 'keys': ['c3', 'c4'], 'target': 'c0', 'n': 1, 'mode': 'prev'}}, {'id': 'da267ab1626b37352a6068fa', 'spec': {'op': 'lag', 'keys': ['c3', 'c4'], 'target': 'c2', 'n': 1, 'mode': 'prev'}}, {'id': 'db7703567e9f010a7a5eccba', 'spec': {'op': 'lag', 'keys': ['c0', 'c1'], 'target': 'c2', 'n': 2, 'mode': 'next'}}, {'id': 'df2b92038526f4b9741d75a8', 'spec': {'op': 'lag', 'keys': ['c1', 'c4'], 'target': 'c0', 'n': 3, 'mode': 'prev'}}, {'id': 'dff610b73fc34c595b0846e3', 'spec': {'op': 'cumcount', 'keys': ['c0', 'c1', 'c2', 'c3', 'c4']}}, {'id': 'e381d602f86b9fdd43ac8c6b', 'spec': {'op': 'lag', 'keys': ['c0', 'c1', 'c4'], 'target': 'c2', 'n': 1, 'mode': 'next'}}, {'id': 'e57b049a2140a92adfeadfe1', 'spec': {'op': 'lag', 'keys': ['c0', 'c1'], 'target': 'c3', 'n': 1, 'mode': 'next'}}, {'id': 'e6bb2a9ca990004a5a367f3b', 'spec': {'op': 'lag', 'keys': ['c2', 'h'], 'target': 'c0', 'n': 1, 'mode': 'next'}}, {'id': 'eab7dcfb04dcd3b2acabaa91', 'spec': {'op': 'lag', 'keys': ['c2', 'c3'], 'target': 'c1', 'n': 1, 'mode': 'prev'}}, {'id': 'ee589958ffa5acf3ea62fc11', 'spec': {'op': 'lag', 'keys': ['c1', 'c3', 'c4'], 'target': 'h', 'n': 3, 'mode': 'prev'}}, {'id': 'f346519c0f4cff57361789fa', 'spec': {'op': 'lag', 'keys': ['c1', 'c3'], 'target': 'h', 'n': 2, 'mode': 'next'}}, {'id': 'f67e8e0e6eb06b6b16d1ec1e', 'spec': {'op': 'lag', 'keys': ['c0', 'c2'], 'target': 'h', 'n': 5, 'mode': 'prev'}}, {'id': 'f78d7724f58355e3def836a1', 'spec': {'op': 'lag', 'keys': ['c0', 'c3', 'c4'], 'target': 'c2', 'n': 1, 'mode': 'prev'}}, {'id': 'fb30f07d97cf8ede760270bc', 'spec': {'op': 'lag', 'keys': ['c0', 'h'], 'target': 'c2', 'n': 2, 'mode': 'prev'}}, {'id': 'fc5f0acdeb17dddd920171d4', 'spec': {'op': 'lag', 'keys': ['c1', 'c2', 'c4'], 'target': 'c0', 'n': 1, 'mode': 'next'}}]
if __name__=="__main__": run_worker()
