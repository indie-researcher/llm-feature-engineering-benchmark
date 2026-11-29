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


# Shared, frozen selection and output functions. No label use in correlation calculation.
import itertools, json, os, time, math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

START=time.monotonic()

def guard():
    if time.monotonic()-START>8*3600:
        print('TIME_GUARD: partial results; no silent subset inference',flush=True)
        raise SystemExit(0)

def canon(s): return json.dumps(s,sort_keys=True,separators=(',',':'))

def rankvec(a):
    a=np.asarray(a,dtype=float); ok=np.isfinite(a)
    if not ok.any(): return np.zeros(len(a),dtype=np.float32)
    # Missingness-aware rank representation: median imputation, separate missingness vector below.
    a=np.where(ok,a,np.median(a[ok])); z=rankdata(a).astype(np.float32); z-=z.mean()
    norm=np.linalg.norm(z); return z/norm if norm else np.zeros_like(z)

def corrmat(vectors,ids):
    R=np.column_stack([rankvec(vectors[i]) for i in ids]); M=np.column_stack([rankvec(~np.isfinite(vectors[i])) for i in ids]);
    C=np.maximum(np.abs(R.T@R),np.abs(M.T@M)); np.clip(C,0,1,out=C); np.fill_diagonal(C,1)
    return C,{i:j for j,i in enumerate(ids)}

def select(pool,scores,C,index,k,penalty=.5):
    # Both selection rules use the same scored candidate pool. MMR uses no extra labels/fits.
    p=sorted(set(pool),key=lambda i:(-scores[i],i)); assert len(p)>=k
    a,b=scores[p[0]],scores[p[-1]]; z={i:(scores[i]-b)/(a-b) if a>b else 0. for i in p}
    selected=[]
    while len(selected)<k:
        def key(i):
            redundancy=max((float(C[index[i],index[j]]) for j in selected),default=0.)
            return (-(z[i]-penalty*redundancy),-scores[i],i)
        selected.append(min((i for i in p if i not in selected),key=key))
    return selected

def diagnostics(ids,scores,C,index):
    p=[float(C[index[a],index[b]]) for a,b in itertools.combinations(ids,2)]
    return dict(mean_abs_rank_or_missing_corr=float(np.mean(p)) if p else 0., mean_single=float(np.mean([scores[i] for i in ids])))

def block_auc(y,p,b):
    ans={}
    for x in np.unique(b):
        ix=b==x; yy=y[ix]
        if len(yy) and yy.min()!=yy.max(): ans[str(int(x))]=float(roc_auc_score(yy,p[ix]))
    return ans

class Journal:
    def __init__(self,name,phash):
        self.path=Path('/kaggle/working')/'night_results.jsonl'; self.path.parent.mkdir(parents=True,exist_ok=True); self.hash=phash; self.name=name; self.done={}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r=json.loads(line); assert r['plan_hash']==phash and r['job']==name
                self.done[r['kind'],r['id']]=r
    def put(self,kind,id,**fields):
        r=dict(plan_hash=self.hash,job=self.name,kind=kind,id=id,**fields)
        if (kind,id) in self.done:
            if self.done[kind,id]!=r: raise RuntimeError('conflicting duplicate '+kind+':'+id)
            return
        with self.path.open('a') as f:
            f.write(json.dumps(r,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
        self.done[kind,id]=r; print(json.dumps(r,allow_nan=False),flush=True)



# This module is appended to the unchanged legacy runner and expanded-grammar worker.
import gc
def td_main():
    global WINDOW_DAY, DAY_START_ROW
    unit_tests(); assert not TEST, 'Unset AF_TEST'
    WINDOW_DAY=CFG['day']; assert WINDOW_DAY in ('2017-11-09','2017-11-07')
    if WINDOW_DAY=='2017-11-07': DAY_START_ROW=0
    journal=Journal(CFG['job'],CFG['plan_hash'])
    W=get_window(Path('/tmp/redundancy_windows')); guard()
    full=Track(W,F['neg_train'],F['neg_eval']); ids=sorted(CFG['specs']); scores=CFG['scores']
    # Rank-correlation estimation on unlabeled proxy events strictly before the training/ES boundary.
    # The rule is day-adaptive; DEV labels supply the same fixed score vector on both days.
    tr_end=int(np.searchsorted(W['t'],3600*F['hours_train'],'left')); tr_end-=int(F['es_frac']*tr_end)
    mask=(W['c0'][:tr_end]%F['proxy_mod']==0)
    P={k:v[:tr_end][mask] for k,v in W.items() if k!='y'}
    assert len(P['t'])>1000
    rng=np.random.default_rng(14021); ix=np.sort(rng.choice(len(P['t']),min(20000,len(P['t'])),replace=False)); vec={}
    for i in ids:
        guard(); a=new_compute(CFG['specs'][i],P); vec[i]=a[ix].copy(); del a
    C,index=corrmat(vec,ids); del vec,P; gc.collect()
    # All choices are made before evaluating new stack labels, including the already-seen Nov7.
    selections={}
    for arm in CFG['arms']:
        pool=arm['pool']; top=arm['top']; mmr=select(pool,scores,C,index,10)
        assert top==sorted(pool,key=lambda i:(-scores[i],i))[:10]
        selections[arm['id']]={'top':top,'mmr':mmr}
        journal.put('selection',arm['id'],top=top,mmr=mmr,top_diag=diagnostics(top,scores,C,index),mmr_diag=diagnostics(mmr,scores,C,index),replaced=10-len(set(top)&set(mmr)))
    # Full-track paired refits, not mixed historical/current fits. Disk cache bounded by used features.
    cache=Path('/tmp')/('night_cols_'+CFG['plan_hash'][:10]); cache.mkdir(exist_ok=True)
    def col(i):
        p=cache/(i+'.npz')
        if not p.exists():
            guard(); a=new_compute(CFG['specs'][i],W); c=full.col(a); del a
            tmp=p.with_suffix('.tmp.npz'); np.savez(tmp,*c); os.replace(tmp,p); del c
        with np.load(p) as z: return tuple(z[f'arr_{j}'] for j in range(3))
    yy=full.yev; bb=np.minimum(11,np.arange(len(yy))*12//len(yy)); fitted={}
    def fit(ids):
        # Identical selected sets use identical canonical column order.
        key=tuple(sorted(ids))
        if key not in fitted:
            guard(); x=[col(i) for i in key]; r=full.fit(x,0); del x
            fitted[key]=dict(auc=float(r['auc']),blocks=block_auc(yy,r['pred'],bb),iters=int(r['iters'])); del r; gc.collect()
        return fitted[key]
    b=fit([]); journal.put('baseline','base',**b,eval_n=len(yy),eval_pos=int(yy.sum()))
    # Evaluate H1 before H2, interleave top/MMR and matched controls.
    for arm in CFG['arms']:
        for rule,sel in selections[arm['id']].items():
            key=('stack',arm['id']+'/'+rule)
            if key in journal.done: continue
            r=fit(sel); journal.put(*key,**r,delta=r['auc']-b['auc'])
    journal.put('complete','done',n_arms=len(CFG['arms']))


CFG={'job': 'td-nov7', 'day': '2017-11-07', 'arms': [{'id': 'H1-01-llm', 'group': 'H1-01', 'kind': 'llm', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'a17788c0c12697534730c44e', '10eeede65a1cbb81e4a89a92', 'f54bcd3479430b3f9f3777f6', '8877fa3ef2052b9973f5d421', '45ee810a827589692137959d', '8f5dd6ef09b186e34f671ae4', 'e10a7c6a2de31c11e9bfa7b7', '4738a20dbd193557d1516c6c', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', '29eb421d2ec82529b4c44caa', 'a45e10a8dfd2a921cba65246', '9f43d388a4a8e419260e3056', '3e85fb4161b099d192fac373', 'e2e113bd63f446bc5ab5ce35'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'a17788c0c12697534730c44e', '10eeede65a1cbb81e4a89a92', 'f54bcd3479430b3f9f3777f6', '8877fa3ef2052b9973f5d421', '45ee810a827589692137959d']}, {'id': 'H1-01-null0', 'group': 'H1-01', 'kind': 'control', 'pool': ['a2be5212e434a1c5ad0b6ada', '327baced0a895d9303764bec', '4916c3f25fa74b09e832690a', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', '1b6a8be35405a6162127f71a', '10eeede65a1cbb81e4a89a92', 'f81a7a9c0b8c01d7336e3f49', 'fb30f07d97cf8ede760270bc', 'cef915efd1d0e22083460169', 'fbc76e202705f894924c16c6', '58c05fd33a69e88c2ced4519', '0967ba11fbf7a80d7a574c0b', '29eb421d2ec82529b4c44caa', 'df4570b1c44c3a43f119c023', '3bd3c00849f560cc083d6dae', '85b85a1768bc37ee15e76a5e', 'b164e161767f8fd3eb465515', '4a041e5013da58aa49197ca0', 'd218bc1de77259587e653e42'], 'top': ['a2be5212e434a1c5ad0b6ada', '327baced0a895d9303764bec', '4916c3f25fa74b09e832690a', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', '1b6a8be35405a6162127f71a', '10eeede65a1cbb81e4a89a92', 'f81a7a9c0b8c01d7336e3f49', 'fb30f07d97cf8ede760270bc', 'cef915efd1d0e22083460169']}, {'id': 'H1-02-llm', 'group': 'H1-02', 'kind': 'llm', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '10eeede65a1cbb81e4a89a92', '8877fa3ef2052b9973f5d421', 'b40d447a7d0282efa8692e9f', 'd0240285ecb4f47d9f656abc', 'e0d8a8d716bfcc1b9fb8eeeb', '4738a20dbd193557d1516c6c', '08994720efe93655c2323a4e', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', '7d131aa1c9dbe7369293367f', '5cf655a91e6d454621977077', '980fdb4bb44d77e1cd46f111', 'ca9f54f9c4629ad088d79077', '496213ec9c44295c509fd49f'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '10eeede65a1cbb81e4a89a92', '8877fa3ef2052b9973f5d421', 'b40d447a7d0282efa8692e9f', 'd0240285ecb4f47d9f656abc']}, {'id': 'H1-02-null0', 'group': 'H1-02', 'kind': 'control', 'pool': ['327baced0a895d9303764bec', 'cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '0a2d35f44fa659ee5791fa68', '8877fa3ef2052b9973f5d421', '778f290a8a603f6dac0128d5', '9249f8edfb6af27f000c4235', '8025853947081919d4bcf0ea', '08994720efe93655c2323a4e', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', '5263dd01ef7fc2ff9eae1ae6', '893283a6a0a4c2c74590177b', '07fcb90e6834a8fbe8f465db', '3bd3c00849f560cc083d6dae', '0b4e0ba23e8942fa84865753', '394d0651ec006a5f7609c6d1'], 'top': ['327baced0a895d9303764bec', 'cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '0a2d35f44fa659ee5791fa68', '8877fa3ef2052b9973f5d421', '778f290a8a603f6dac0128d5', '9249f8edfb6af27f000c4235']}, {'id': 'H1-03-llm', 'group': 'H1-03', 'kind': 'llm', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '525ebdf9651c925b72b00cb6', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '6075b2bae315e8b9c6f875cf', 'e0d8a8d716bfcc1b9fb8eeeb', 'f81a7a9c0b8c01d7336e3f49', '9249f8edfb6af27f000c4235', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', 'f2a859ca6a80c7a2c9c38914', '736eec9c616ecb016fd12e62', 'd2b2490864d34768d4a04575', '211d62227983ccf2d3cf2044', 'ca9f54f9c4629ad088d79077', '496213ec9c44295c509fd49f', '9662584e6a10ef55a552ca23', 'f85fc89462b62fa43e6df8b4'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '525ebdf9651c925b72b00cb6', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '6075b2bae315e8b9c6f875cf', 'e0d8a8d716bfcc1b9fb8eeeb', 'f81a7a9c0b8c01d7336e3f49', '9249f8edfb6af27f000c4235']}, {'id': 'H1-03-null0', 'group': 'H1-03', 'kind': 'control', 'pool': ['a2be5212e434a1c5ad0b6ada', '327baced0a895d9303764bec', '1a4e98953f2d2b3f28999da2', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '525ebdf9651c925b72b00cb6', '4d1a40e964b8d801f9037ead', 'c6d084537a3191f157e06914', 'e01597aef68935eb4721c59c', 'a17788c0c12697534730c44e', 'cf9fb95f91f714da9024bb09', 'cef915efd1d0e22083460169', '9666c8327f7072c971b53d27', 'e6665d243694f13be766cfee', '07fcb90e6834a8fbe8f465db', 'a7a744d13eec194a19722e2b', 'd4e3b9b663436e6d2f7fc25b', '6932b226f8c7bc6fbf4aa61d', '355674b1a00d8fcea92dc26c', '3e85fb4161b099d192fac373'], 'top': ['a2be5212e434a1c5ad0b6ada', '327baced0a895d9303764bec', '1a4e98953f2d2b3f28999da2', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '525ebdf9651c925b72b00cb6', '4d1a40e964b8d801f9037ead', 'c6d084537a3191f157e06914', 'e01597aef68935eb4721c59c', 'a17788c0c12697534730c44e']}, {'id': 'H1-04-llm', 'group': 'H1-04', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', '9a23949edd4163e17ef43992', 'e89df1831a3fef822366bd0c', 'ee3c29bf985776a181bb9973', '5fa7e640e46d93e4a540f2af', '44ccd527ee6e41c0843f63c5', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6', '42b5acfa0d3da47fb9c346c8', 'f9c4e1bcef00ead6497bb81d', 'cf9fb95f91f714da9024bb09', '4ebbe762bdc39b95059a121d', '7208fea7d72718507710915f', 'aa4a40b783a46767c24bcc4c', '25a1b27b2f7f9db90dd2ab10', 'd4dbee1d25877729705ee1df'], 'top': ['1c38594fca27b5ed78e532b8', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', '9a23949edd4163e17ef43992', 'e89df1831a3fef822366bd0c', 'ee3c29bf985776a181bb9973', '5fa7e640e46d93e4a540f2af', '44ccd527ee6e41c0843f63c5', '10eeede65a1cbb81e4a89a92']}, {'id': 'H1-04-null0', 'group': 'H1-04', 'kind': 'control', 'pool': ['327baced0a895d9303764bec', '4d1a40e964b8d801f9037ead', '7ec1db3bc1902ca67a68ffe1', 'f502ebc1302919c51165e483', '42b5acfa0d3da47fb9c346c8', 'f9c4e1bcef00ead6497bb81d', 'cef915efd1d0e22083460169', '2b3960bfaa7d2848c5e7abd3', '0967ba11fbf7a80d7a574c0b', '9d0b3219a99902850cc5eef8', '9b066c76d035c60d054a999e', 'b865d05625fdd740eb8c8d61', 'a45e10a8dfd2a921cba65246', 'fae5b7c7c3d3ab411eafb482', 'af4d6a7f456ab957a315b7e0', '16a0fbd6409846ab6bb05a73', '9ac822ca11fe8ba03803a79c', 'c42d6b49f71a80cd1c73cc3f', '15d90083877b893860db9fb3', 'c5e3bcf565a86fd95499f5b0'], 'top': ['327baced0a895d9303764bec', '4d1a40e964b8d801f9037ead', '7ec1db3bc1902ca67a68ffe1', 'f502ebc1302919c51165e483', '42b5acfa0d3da47fb9c346c8', 'f9c4e1bcef00ead6497bb81d', 'cef915efd1d0e22083460169', '2b3960bfaa7d2848c5e7abd3', '0967ba11fbf7a80d7a574c0b', '9d0b3219a99902850cc5eef8']}, {'id': 'H1-05-llm', 'group': 'H1-05', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', '7b6b38519a2dde798063f4e0', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', '9a23949edd4163e17ef43992', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', 'f10e6f76d9942401a48f79f9', '1b6a8be35405a6162127f71a', '0a2d35f44fa659ee5791fa68', 'b63ce9c51b4012942ec18244', '44ccd527ee6e41c0843f63c5', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6', '829f38cd857db8571db85c93', 'eac1d5770400e1c12718896d', '42b5acfa0d3da47fb9c346c8', '1cc4799041d9235eb7e6e2d7'], 'top': ['1c38594fca27b5ed78e532b8', '7b6b38519a2dde798063f4e0', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', '9a23949edd4163e17ef43992', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', 'f10e6f76d9942401a48f79f9', '1b6a8be35405a6162127f71a']}, {'id': 'H1-05-null0', 'group': 'H1-05', 'kind': 'control', 'pool': ['525ebdf9651c925b72b00cb6', '0ed41ffa7f9b21c167e13884', '829f38cd857db8571db85c93', 'b7c2effe430cd3bb571745dd', 'cf9fb95f91f714da9024bb09', 'cef915efd1d0e22083460169', 'f8b0e1cc82105aa0acce48d0', '15957acc6288863ed5204d9b', '771aa1c1309af6da96e2abc1', 'db9accc3267ffd0eb23ecbde', 'f9344fa0c765ff26a29cd307', '9be5371753d0d871d2256eac', '1b3df36d95a5fd7476e90c43', '1231335a8f8f8dfa08e2fcca', '15733ed156a7a74989266da1', '0b4fd88609721ecb8ba8c383', 'ff3e4e91d8d785be4783296d', 'c42d6b49f71a80cd1c73cc3f', 'e2e113bd63f446bc5ab5ce35', 'c5771519f25b7424957103bf'], 'top': ['525ebdf9651c925b72b00cb6', '0ed41ffa7f9b21c167e13884', '829f38cd857db8571db85c93', 'b7c2effe430cd3bb571745dd', 'cf9fb95f91f714da9024bb09', 'cef915efd1d0e22083460169', 'f8b0e1cc82105aa0acce48d0', '15957acc6288863ed5204d9b', '771aa1c1309af6da96e2abc1', 'db9accc3267ffd0eb23ecbde']}, {'id': 'H1-06-llm', 'group': 'H1-06', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '9a23949edd4163e17ef43992', 'ee3c29bf985776a181bb9973', 'bb01d496aa7c63d639970f17', 'b3cf4d683b127b244a6a539c', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6', 'c0617b86c64d9f0f02fb846d', 'f13aeac42369f350223bec0b', 'f9c4e1bcef00ead6497bb81d', '08994720efe93655c2323a4e', 'cf9fb95f91f714da9024bb09', '7208fea7d72718507710915f', 'e5c2fac7d3bd70892ca12958', '76e7168e59b546fbaafe7422', 'd404267ca0baca334c7eb270', 'aab954cd890fc2501ede0242'], 'top': ['1c38594fca27b5ed78e532b8', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '9a23949edd4163e17ef43992', 'ee3c29bf985776a181bb9973', 'bb01d496aa7c63d639970f17', 'b3cf4d683b127b244a6a539c', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6']}, {'id': 'H1-06-null0', 'group': 'H1-06', 'kind': 'control', 'pool': ['54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', '2e44e67b90f1147972088faa', 'a17788c0c12697534730c44e', '4e4d7cc7828ab040e0c63283', 'fbc76e202705f894924c16c6', '0967ba11fbf7a80d7a574c0b', 'ee589958ffa5acf3ea62fc11', 'b865d05625fdd740eb8c8d61', '40d92abbe49bb94b331dab5c', '27372c6edb08e7ce3c48c628', 'c5e4cfd2b19466afa5179a4b', '429d0aebe808dd95b2a76b74', 'c42d6b49f71a80cd1c73cc3f', '407706c2a1a553eebd7948fa', '87ed32320895de591df300e7', '3e85fb4161b099d192fac373', '5ba333deac42ddbeacac7eda', '7fdf172ffb6106a55045f85b', 'f78d7724f58355e3def836a1'], 'top': ['54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', '2e44e67b90f1147972088faa', 'a17788c0c12697534730c44e', '4e4d7cc7828ab040e0c63283', 'fbc76e202705f894924c16c6', '0967ba11fbf7a80d7a574c0b', 'ee589958ffa5acf3ea62fc11', 'b865d05625fdd740eb8c8d61', '40d92abbe49bb94b331dab5c']}, {'id': 'H1-07-llm', 'group': 'H1-07', 'kind': 'llm', 'pool': ['0c4dc7bae9b3226dc8e0b877', '0a2d35f44fa659ee5791fa68', '35a75c95ddaddc81b5f0abff', '778f290a8a603f6dac0128d5', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', '9711cdce05200c16f768316d', '73530a04b67ad26f450aba52', '25a85f8ce269be46a380573d', '496213ec9c44295c509fd49f', '42d051fd6bbc5cbb18c4b845', 'f757676d70cafd1cc59369da', '63b1af84fbce8209e21673d4', '109774fe31efbf665e3910b8', '3c6c68ceb5d0abaf16b671ea', 'decd431a6ca21bcbc0fee812', 'a88ed96d027abd3dff3e6a7d', '08b13c6717157c147d5e61e0'], 'top': ['0c4dc7bae9b3226dc8e0b877', '0a2d35f44fa659ee5791fa68', '35a75c95ddaddc81b5f0abff', '778f290a8a603f6dac0128d5', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', '9711cdce05200c16f768316d', '73530a04b67ad26f450aba52']}, {'id': 'H1-07-null0', 'group': 'H1-07', 'kind': 'control', 'pool': ['525ebdf9651c925b72b00cb6', 'ba237cc58c7143d48d90e049', '23ed9817da6589bd213a3520', '8c93b528fe6af172cf503462', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', '82e05e6ec386c53fbd4fc082', '1cc4799041d9235eb7e6e2d7', '9d0b3219a99902850cc5eef8', 'fa5955f35b781421efdad267', 'ca9f54f9c4629ad088d79077', '79f782fb94cd4fb213e3b4bd', '496213ec9c44295c509fd49f', '372774115e97889fe0282725', 'dbf738dde011dd68556da263', 'fcf3c026d497b9c4057a24a9', 'da19160f6acea656ddff6bfe', 'decd431a6ca21bcbc0fee812', '407706c2a1a553eebd7948fa', 'a7c231ce619394b9b23bfbfa'], 'top': ['525ebdf9651c925b72b00cb6', 'ba237cc58c7143d48d90e049', '23ed9817da6589bd213a3520', '8c93b528fe6af172cf503462', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', '82e05e6ec386c53fbd4fc082', '1cc4799041d9235eb7e6e2d7', '9d0b3219a99902850cc5eef8', 'fa5955f35b781421efdad267']}, {'id': 'H1-08-llm', 'group': 'H1-08', 'kind': 'llm', 'pool': ['cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'd0939c75c4e7141903056a79', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '173ca41bf30deab13d0fee97', '5a901ae1d8263be3b96a1835', 'b067830030719ea260411a75', '10eeede65a1cbb81e4a89a92', 'f54bcd3479430b3f9f3777f6', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', 'fb30f07d97cf8ede760270bc', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', '94a7f948768071023596a7ab', 'cde1643cbe8396b9062833b2', '9711cdce05200c16f768316d', '039cdc4e872a34507cb5ef08'], 'top': ['cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'd0939c75c4e7141903056a79', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '173ca41bf30deab13d0fee97', '5a901ae1d8263be3b96a1835', 'b067830030719ea260411a75', '10eeede65a1cbb81e4a89a92']}, {'id': 'H1-08-null0', 'group': 'H1-08', 'kind': 'control', 'pool': ['a2be5212e434a1c5ad0b6ada', 'd82a82eafe4fe4aab2c7cce4', 'ac4bc7bb2b61c80734dbed47', 'd0a92ce80d0ca3c9f19304b5', 'c6d084537a3191f157e06914', '44ccd527ee6e41c0843f63c5', '8877fa3ef2052b9973f5d421', '4e4d7cc7828ab040e0c63283', 'fb30f07d97cf8ede760270bc', 'cef915efd1d0e22083460169', '1633e9bb6b72521fcc070388', 'a748768c7bdf98c8c16b9b73', '0967ba11fbf7a80d7a574c0b', '7fd6b4560e027b03f5c06445', 'd26085867852abf008898ebd', '097b9ab5199f93ccb1181f88', '8301e8be7311e99115720ff3', '5d873a3c50feec7d55113681', '0fdef9bc5ff8ff8f34894e65', '7e3b949f403004efeef014a3'], 'top': ['a2be5212e434a1c5ad0b6ada', 'd82a82eafe4fe4aab2c7cce4', 'ac4bc7bb2b61c80734dbed47', 'd0a92ce80d0ca3c9f19304b5', 'c6d084537a3191f157e06914', '44ccd527ee6e41c0843f63c5', '8877fa3ef2052b9973f5d421', '4e4d7cc7828ab040e0c63283', 'fb30f07d97cf8ede760270bc', 'cef915efd1d0e22083460169']}, {'id': 'H1-09-llm', 'group': 'H1-09', 'kind': 'llm', 'pool': ['a2be5212e434a1c5ad0b6ada', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'edb3380bd03e786bc0e1c140', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'a17788c0c12697534730c44e', '778f290a8a603f6dac0128d5', 'd5ec7aecc110fb9634485bf8', '42b5acfa0d3da47fb9c346c8', '67e40894c17c60f6727e72d2', 'cf9fb95f91f714da9024bb09', 'cef915efd1d0e22083460169', 'f8b0e1cc82105aa0acce48d0', 'bcb66f7339e86bfedb134bf1', 'cde1643cbe8396b9062833b2', 'a415abcd90cdbc58f929c83e', 'beb9d3dd8a9f2b9607edf257', 'ca9f54f9c4629ad088d79077', '1231335a8f8f8dfa08e2fcca'], 'top': ['a2be5212e434a1c5ad0b6ada', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'edb3380bd03e786bc0e1c140', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'a17788c0c12697534730c44e', '778f290a8a603f6dac0128d5', 'd5ec7aecc110fb9634485bf8', '42b5acfa0d3da47fb9c346c8']}, {'id': 'H1-09-null0', 'group': 'H1-09', 'kind': 'control', 'pool': ['cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'c6d084537a3191f157e06914', 'f54bcd3479430b3f9f3777f6', '37f13cc6e384c9a5305de60e', '42b5acfa0d3da47fb9c346c8', '1cc4799041d9235eb7e6e2d7', '4be85b7da95755412bb748d0', 'cef915efd1d0e22083460169', 'fbc76e202705f894924c16c6', '52fd2c8ea780d4afb97af23f', '893283a6a0a4c2c74590177b', '496213ec9c44295c509fd49f', '39a4e3b2e045c04414ac55d6', 'bea99f6d1f12f93fc16b4083', 'f757676d70cafd1cc59369da', 'b610791a0c1cd90dbc8c0fa0', '67e78a77c53b2ac1787fc7d5', 'fcf3c026d497b9c4057a24a9'], 'top': ['cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'c6d084537a3191f157e06914', 'f54bcd3479430b3f9f3777f6', '37f13cc6e384c9a5305de60e', '42b5acfa0d3da47fb9c346c8', '1cc4799041d9235eb7e6e2d7', '4be85b7da95755412bb748d0', 'cef915efd1d0e22083460169']}, {'id': 'H1-10-llm', 'group': 'H1-10', 'kind': 'llm', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '1f3f6c91d74d033ebeb95d4b', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', '10eeede65a1cbb81e4a89a92', '4c158bf5ab0b50e3ebd19491', 'e0d8a8d716bfcc1b9fb8eeeb', 'd55652677c739c67e296476e', '1b5cc7e79d1d863c29430c1c', '082fbebfb975e3cbc796a806', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', 'bcb66f7339e86bfedb134bf1', '1255621644050cf9b9414354', '2fa237dd4645a07b9b06a38e', 'ca9f54f9c4629ad088d79077', '496213ec9c44295c509fd49f'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '1f3f6c91d74d033ebeb95d4b', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', '10eeede65a1cbb81e4a89a92', '4c158bf5ab0b50e3ebd19491', 'e0d8a8d716bfcc1b9fb8eeeb']}, {'id': 'H1-10-null0', 'group': 'H1-10', 'kind': 'control', 'pool': ['c6d084537a3191f157e06914', '8877fa3ef2052b9973f5d421', 'e0d8a8d716bfcc1b9fb8eeeb', '091251bca6ea091d0b99d5ca', 'cf9fb95f91f714da9024bb09', '92d10e6f0d70932448d2b332', '5495cc8401e65f9b51420562', '1ba35fe7643c84249f41ceec', '2fa237dd4645a07b9b06a38e', 'f5739cd7f833c8bd14bdbd55', 'ebe55f30e8d44a8a98fafa15', '362145e140f7a3a2ac5aff17', '3092c352d84e53078229ed7a', '3b3a8faba88d940fdaae6359', 'fe99b88ff6e687169ea69d60', '793d752c191bb591c02c42d6', 'fc8e60a3db2a16032fd6e283', 'fd2179999bf84b5a020bb719', '1d744db9aa7d81c878b323f9', '83d8504dfcd310737d4ca856'], 'top': ['c6d084537a3191f157e06914', '8877fa3ef2052b9973f5d421', 'e0d8a8d716bfcc1b9fb8eeeb', '091251bca6ea091d0b99d5ca', 'cf9fb95f91f714da9024bb09', '92d10e6f0d70932448d2b332', '5495cc8401e65f9b51420562', '1ba35fe7643c84249f41ceec', '2fa237dd4645a07b9b06a38e', 'f5739cd7f833c8bd14bdbd55']}, {'id': 'H1-11-llm', 'group': 'H1-11', 'kind': 'llm', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '1f3f6c91d74d033ebeb95d4b', '62ffdd382c96df648f94d62a', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', 'bb01d496aa7c63d639970f17', '10eeede65a1cbb81e4a89a92', 'e0d8a8d716bfcc1b9fb8eeeb', '67e40894c17c60f6727e72d2', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', 'a415abcd90cdbc58f929c83e', '9711cdce05200c16f768316d', 'aab954cd890fc2501ede0242', 'ec7da80c90f2414f43177cef', 'a36b9883382b67375442a441', '1255621644050cf9b9414354'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '1f3f6c91d74d033ebeb95d4b', '62ffdd382c96df648f94d62a', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', 'bb01d496aa7c63d639970f17', '10eeede65a1cbb81e4a89a92', 'e0d8a8d716bfcc1b9fb8eeeb']}, {'id': 'H1-11-null0', 'group': 'H1-11', 'kind': 'control', 'pool': ['327baced0a895d9303764bec', '525ebdf9651c925b72b00cb6', 'c6d084537a3191f157e06914', '0a2d35f44fa659ee5791fa68', 'f02ad353681082c8a72a39ff', 'cef915efd1d0e22083460169', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', 'a415abcd90cdbc58f929c83e', '9bbd2a51c20742e41be9bc0e', 'cc296bd4b6d62ad0ebb60cf4', 'fc97d164719ea1ec3dc68cfb', '77ac36fe699895b09dfff99a', '85aeae2c2748d709174d62e5', '8ec99793b58457e986481ab1', '5d873a3c50feec7d55113681', '54aa8292d2a265aab2cff860', '69e609d89a4f1e59eefe4577', '87ed32320895de591df300e7', '83d8504dfcd310737d4ca856'], 'top': ['327baced0a895d9303764bec', '525ebdf9651c925b72b00cb6', 'c6d084537a3191f157e06914', '0a2d35f44fa659ee5791fa68', 'f02ad353681082c8a72a39ff', 'cef915efd1d0e22083460169', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', 'a415abcd90cdbc58f929c83e', '9bbd2a51c20742e41be9bc0e']}, {'id': 'H1-12-llm', 'group': 'H1-12', 'kind': 'llm', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', 'b63ce9c51b4012942ec18244', '10eeede65a1cbb81e4a89a92', 'e0d8a8d716bfcc1b9fb8eeeb', '20b893924c6511b4bc506fa1', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0', 'd9334bdaf54d6020998cf77d', '477b6ea51edd898e905ed3c8', '4970c4ffabd0c3e1e5d7625d', 'b5bfa59f2111269e77adbd07', 'a36b9883382b67375442a441', '1255621644050cf9b9414354', '0e089fcf99146f7c4b25c828', 'ca9f54f9c4629ad088d79077'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', 'b63ce9c51b4012942ec18244', '10eeede65a1cbb81e4a89a92', 'e0d8a8d716bfcc1b9fb8eeeb', '20b893924c6511b4bc506fa1']}, {'id': 'H1-12-null0', 'group': 'H1-12', 'kind': 'control', 'pool': ['327baced0a895d9303764bec', '0a2d35f44fa659ee5791fa68', '35a75c95ddaddc81b5f0abff', '513b1b6896e827789db1a0fb', '8f5dd6ef09b186e34f671ae4', 'f8037058394f8766c9e8d253', 'ca802a73a7cd016a8738f1dc', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', 'bc9f4106f4c753b32f1fb6ca', '0516ab67157438d255458edb', '4f131a62698efa5e0107fbb0', 'd2b2490864d34768d4a04575', '496213ec9c44295c509fd49f', 'bea99f6d1f12f93fc16b4083', 'ba677359db827ffdd72dcd82', 'e2e113bd63f446bc5ab5ce35', '395f85a11983b616f2c290ad', '5273e9636471bba41daec4d9', 'dffdb817259ad69f3d344f4a'], 'top': ['327baced0a895d9303764bec', '0a2d35f44fa659ee5791fa68', '35a75c95ddaddc81b5f0abff', '513b1b6896e827789db1a0fb', '8f5dd6ef09b186e34f671ae4', 'f8037058394f8766c9e8d253', 'ca802a73a7cd016a8738f1dc', 'f8b0e1cc82105aa0acce48d0', '477b6ea51edd898e905ed3c8', 'bc9f4106f4c753b32f1fb6ca']}, {'id': 'H2-within-1', 'group': 'H2-within-1', 'kind': 'within', 'pool': ['327baced0a895d9303764bec', '8e41bd5ad47a144a333cd043', '525ebdf9651c925b72b00cb6', 'ac4bc7bb2b61c80734dbed47', 'c6d084537a3191f157e06914', '6075b2bae315e8b9c6f875cf', 'a17788c0c12697534730c44e', '10eeede65a1cbb81e4a89a92', 'f54bcd3479430b3f9f3777f6', '8877fa3ef2052b9973f5d421', 'b40d447a7d0282efa8692e9f', 'd0240285ecb4f47d9f656abc', '45ee810a827589692137959d', '8f5dd6ef09b186e34f671ae4', 'e0d8a8d716bfcc1b9fb8eeeb', 'f81a7a9c0b8c01d7336e3f49', 'e10a7c6a2de31c11e9bfa7b7', '4738a20dbd193557d1516c6c', '9249f8edfb6af27f000c4235', '08994720efe93655c2323a4e'], 'top': ['327baced0a895d9303764bec', '8e41bd5ad47a144a333cd043', '525ebdf9651c925b72b00cb6', 'ac4bc7bb2b61c80734dbed47', 'c6d084537a3191f157e06914', '6075b2bae315e8b9c6f875cf', 'a17788c0c12697534730c44e', '10eeede65a1cbb81e4a89a92', 'f54bcd3479430b3f9f3777f6', '8877fa3ef2052b9973f5d421']}, {'id': 'H2-within-2', 'group': 'H2-within-2', 'kind': 'within', 'pool': ['1c38594fca27b5ed78e532b8', '7b6b38519a2dde798063f4e0', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', 'e89df1831a3fef822366bd0c', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', '5fa7e640e46d93e4a540f2af', 'f10e6f76d9942401a48f79f9', '1b6a8be35405a6162127f71a', 'bb01d496aa7c63d639970f17', '0a2d35f44fa659ee5791fa68', 'b3cf4d683b127b244a6a539c', 'b63ce9c51b4012942ec18244', '44ccd527ee6e41c0843f63c5', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6', 'c0617b86c64d9f0f02fb846d'], 'top': ['1c38594fca27b5ed78e532b8', '7b6b38519a2dde798063f4e0', '327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '62ffdd382c96df648f94d62a', 'e89df1831a3fef822366bd0c', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', '5fa7e640e46d93e4a540f2af', 'f10e6f76d9942401a48f79f9']}, {'id': 'H2-within-3', 'group': 'H2-within-3', 'kind': 'within', 'pool': ['a2be5212e434a1c5ad0b6ada', 'cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'edb3380bd03e786bc0e1c140', 'd0939c75c4e7141903056a79', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '173ca41bf30deab13d0fee97', '5a901ae1d8263be3b96a1835', 'b067830030719ea260411a75', '0a2d35f44fa659ee5791fa68', 'a17788c0c12697534730c44e', 'f54bcd3479430b3f9f3777f6', '778f290a8a603f6dac0128d5', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', 'fb30f07d97cf8ede760270bc', 'cef915efd1d0e22083460169', 'f8b0e1cc82105aa0acce48d0'], 'top': ['a2be5212e434a1c5ad0b6ada', 'cc425bc4aa5f697a84118400', '54c9d82f29b6f5d183a1d92c', 'ac4bc7bb2b61c80734dbed47', 'edb3380bd03e786bc0e1c140', 'd0939c75c4e7141903056a79', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '173ca41bf30deab13d0fee97', '5a901ae1d8263be3b96a1835']}, {'id': 'H2-within-4', 'group': 'H2-within-4', 'kind': 'within', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '1f3f6c91d74d033ebeb95d4b', '62ffdd382c96df648f94d62a', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', 'bb01d496aa7c63d639970f17', 'b63ce9c51b4012942ec18244', '10eeede65a1cbb81e4a89a92', '4c158bf5ab0b50e3ebd19491', 'e0d8a8d716bfcc1b9fb8eeeb', 'd55652677c739c67e296476e', '1b5cc7e79d1d863c29430c1c', '20b893924c6511b4bc506fa1', '082fbebfb975e3cbc796a806', '67e40894c17c60f6727e72d2', 'cf9fb95f91f714da9024bb09', 'f8b0e1cc82105aa0acce48d0'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '1f3f6c91d74d033ebeb95d4b', '62ffdd382c96df648f94d62a', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'b067830030719ea260411a75', 'bb01d496aa7c63d639970f17', 'b63ce9c51b4012942ec18244']}, {'id': 'H2-mixed-1', 'group': 'H2-mixed-1', 'kind': 'mixed', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '9a23949edd4163e17ef43992', 'e89df1831a3fef822366bd0c', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', '173ca41bf30deab13d0fee97', '5fa7e640e46d93e4a540f2af', 'b63ce9c51b4012942ec18244', '44ccd527ee6e41c0843f63c5', '35a75c95ddaddc81b5f0abff', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', '42b5acfa0d3da47fb9c346c8', '20b893924c6511b4bc506fa1', 'fb30f07d97cf8ede760270bc', 'f8b0e1cc82105aa0acce48d0', 'd9334bdaf54d6020998cf77d', '4ebbe762bdc39b95059a121d', '7208fea7d72718507710915f'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '9a23949edd4163e17ef43992', 'e89df1831a3fef822366bd0c', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', '173ca41bf30deab13d0fee97', '5fa7e640e46d93e4a540f2af', 'b63ce9c51b4012942ec18244', '44ccd527ee6e41c0843f63c5']}, {'id': 'H2-mixed-2', 'group': 'H2-mixed-2', 'kind': 'mixed', 'pool': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '525ebdf9651c925b72b00cb6', '1f3f6c91d74d033ebeb95d4b', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '0a2d35f44fa659ee5791fa68', '6075b2bae315e8b9c6f875cf', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'e0d8a8d716bfcc1b9fb8eeeb', 'd55652677c739c67e296476e', 'd5ec7aecc110fb9634485bf8', '1b5cc7e79d1d863c29430c1c', 'f81a7a9c0b8c01d7336e3f49', '9249f8edfb6af27f000c4235', '082fbebfb975e3cbc796a806', 'cf9fb95f91f714da9024bb09'], 'top': ['327baced0a895d9303764bec', '54c9d82f29b6f5d183a1d92c', '8e41bd5ad47a144a333cd043', '525ebdf9651c925b72b00cb6', '1f3f6c91d74d033ebeb95d4b', 'ac4bc7bb2b61c80734dbed47', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', '0a2d35f44fa659ee5791fa68', '6075b2bae315e8b9c6f875cf']}, {'id': 'H2-mixed-3', 'group': 'H2-mixed-3', 'kind': 'mixed', 'pool': ['1c38594fca27b5ed78e532b8', '7b6b38519a2dde798063f4e0', '327baced0a895d9303764bec', '8e41bd5ad47a144a333cd043', '1f3f6c91d74d033ebeb95d4b', '9a23949edd4163e17ef43992', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', 'f10e6f76d9942401a48f79f9', 'b067830030719ea260411a75', '1b6a8be35405a6162127f71a', '0a2d35f44fa659ee5791fa68', '44ccd527ee6e41c0843f63c5', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6', '8877fa3ef2052b9973f5d421', 'b40d447a7d0282efa8692e9f', '829f38cd857db8571db85c93'], 'top': ['1c38594fca27b5ed78e532b8', '7b6b38519a2dde798063f4e0', '327baced0a895d9303764bec', '8e41bd5ad47a144a333cd043', '1f3f6c91d74d033ebeb95d4b', '9a23949edd4163e17ef43992', '0c4dc7bae9b3226dc8e0b877', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', 'f10e6f76d9942401a48f79f9']}, {'id': 'H2-mixed-4', 'group': 'H2-mixed-4', 'kind': 'mixed', 'pool': ['a2be5212e434a1c5ad0b6ada', '327baced0a895d9303764bec', '62ffdd382c96df648f94d62a', 'ac4bc7bb2b61c80734dbed47', '9a23949edd4163e17ef43992', 'e89df1831a3fef822366bd0c', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', '5fa7e640e46d93e4a540f2af', '6075b2bae315e8b9c6f875cf', 'a17788c0c12697534730c44e', '10eeede65a1cbb81e4a89a92', '35a75c95ddaddc81b5f0abff', 'f54bcd3479430b3f9f3777f6', '778f290a8a603f6dac0128d5', 'e0d8a8d716bfcc1b9fb8eeeb', 'd5ec7aecc110fb9634485bf8', '42b5acfa0d3da47fb9c346c8', 'f81a7a9c0b8c01d7336e3f49', 'f9c4e1bcef00ead6497bb81d'], 'top': ['a2be5212e434a1c5ad0b6ada', '327baced0a895d9303764bec', '62ffdd382c96df648f94d62a', 'ac4bc7bb2b61c80734dbed47', '9a23949edd4163e17ef43992', 'e89df1831a3fef822366bd0c', 'c6d084537a3191f157e06914', 'ee3c29bf985776a181bb9973', '5fa7e640e46d93e4a540f2af', '6075b2bae315e8b9c6f875cf']}], 'groups': [{'id': 'H1-01', 'arms': ['H1-01-llm', 'H1-01-null0']}, {'id': 'H1-02', 'arms': ['H1-02-llm', 'H1-02-null0']}, {'id': 'H1-03', 'arms': ['H1-03-llm', 'H1-03-null0']}, {'id': 'H1-04', 'arms': ['H1-04-llm', 'H1-04-null0']}, {'id': 'H1-05', 'arms': ['H1-05-llm', 'H1-05-null0']}, {'id': 'H1-06', 'arms': ['H1-06-llm', 'H1-06-null0']}, {'id': 'H1-07', 'arms': ['H1-07-llm', 'H1-07-null0']}, {'id': 'H1-08', 'arms': ['H1-08-llm', 'H1-08-null0']}, {'id': 'H1-09', 'arms': ['H1-09-llm', 'H1-09-null0']}, {'id': 'H1-10', 'arms': ['H1-10-llm', 'H1-10-null0']}, {'id': 'H1-11', 'arms': ['H1-11-llm', 'H1-11-null0']}, {'id': 'H1-12', 'arms': ['H1-12-llm', 'H1-12-null0']}, {'id': 'H2-within-1', 'arms': ['H2-within-1']}, {'id': 'H2-within-2', 'arms': ['H2-within-2']}, {'id': 'H2-within-3', 'arms': ['H2-within-3']}, {'id': 'H2-within-4', 'arms': ['H2-within-4']}, {'id': 'H2-mixed-1', 'arms': ['H2-mixed-1']}, {'id': 'H2-mixed-2', 'arms': ['H2-mixed-2']}, {'id': 'H2-mixed-3', 'arms': ['H2-mixed-3']}, {'id': 'H2-mixed-4', 'arms': ['H2-mixed-4']}], 'specs': {'039cdc4e872a34507cb5ef08': {'keys': ['c0', 'c2', 'h'], 'op': 'nunique', 'target': 'c3'}, '0516ab67157438d255458edb': {'den': {'keys': ['c1'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '07fcb90e6834a8fbe8f465db': {'den': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c2'], 'op': 'cumcount'}, 'op': 'ratio'}, '082fbebfb975e3cbc796a806': {'keys': ['c0', 'h'], 'mode': 'min', 'n': 5, 'op': 'roll', 'target': 'c1'}, '08994720efe93655c2323a4e': {'keys': ['c0', 'c2'], 'op': 'nunique', 'target': 'c3'}, '08b13c6717157c147d5e61e0': {'keys': ['c1', 'c3', 'c4'], 'op': 'nunique', 'target': 'c2'}, '091251bca6ea091d0b99d5ca': {'keys': ['c0', 'h'], 'op': 'nunique', 'target': 'c4'}, '0967ba11fbf7a80d7a574c0b': {'keys': ['c0', 'c3', 'h'], 'op': 'cumcount'}, '097b9ab5199f93ccb1181f88': {'den': {'keys': ['c4', 'h'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c4', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, '0a2d35f44fa659ee5791fa68': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '0b4e0ba23e8942fa84865753': {'keys': ['c1', 'c2'], 'op': 'nunique', 'target': 'h'}, '0b4fd88609721ecb8ba8c383': {'keys': ['c1', 'c2'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'h'}, '0c4dc7bae9b3226dc8e0b877': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'c2'}, '0e089fcf99146f7c4b25c828': {'keys': ['c0', 'c2'], 'mode': 'mean', 'n': 20, 'op': 'roll', 'target': 'c4'}, '0ed41ffa7f9b21c167e13884': {'den': {'keys': ['c0'], 'op': 'nunique', 'target': 'c2'}, 'num': {'keys': ['c0'], 'op': 'nunique', 'target': 'c3'}, 'op': 'ratio'}, '0fdef9bc5ff8ff8f34894e65': {'keys': ['c1', 'c2'], 'mode': 'min', 'n': 8, 'op': 'roll', 'target': 'h'}, '109774fe31efbf665e3910b8': {'keys': ['c0', 'c2'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'h'}, '10eeede65a1cbb81e4a89a92': {'keys': ['c0', 'h'], 'op': 'nunique', 'target': 'c1'}, '1231335a8f8f8dfa08e2fcca': {'keys': ['c1', 'c3'], 'mode': 'mean', 'n': 3, 'op': 'roll', 'target': 'h'}, '1255621644050cf9b9414354': {'den': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'c2'}, 'op': 'ratio'}, '15733ed156a7a74989266da1': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'h'}, '15957acc6288863ed5204d9b': {'keys': ['c0', 'c3'], 'mode': 'std', 'n': 10, 'op': 'roll', 'target': 'h'}, '15d90083877b893860db9fb3': {'keys': ['c2', 'c4'], 'mode': 'std', 'n': 3, 'op': 'roll', 'target': 'h'}, '1633e9bb6b72521fcc070388': {'keys': ['c0', 'c3'], 'mode': 'max', 'n': 3, 'op': 'roll', 'target': 'c2'}, '16a0fbd6409846ab6bb05a73': {'keys': ['c0', 'c3', 'c4'], 'op': 'nunique', 'target': 'c2'}, '173ca41bf30deab13d0fee97': {'keys': ['c0', 'c3'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'c2'}, '1a4e98953f2d2b3f28999da2': {'keys': ['c0', 'c2', 'c3'], 'op': 'nunique', 'target': 'c4'}, '1b3df36d95a5fd7476e90c43': {'keys': ['c1', 'c4'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, '1b5cc7e79d1d863c29430c1c': {'keys': ['c0', 'h'], 'mode': 'max', 'n': 5, 'op': 'roll', 'target': 'c1'}, '1b6a8be35405a6162127f71a': {'keys': ['c0', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, '1ba35fe7643c84249f41ceec': {'den': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2'], 'op': 'nunique', 'target': 'c3'}, 'op': 'ratio'}, '1c38594fca27b5ed78e532b8': {'keys': ['c0'], 'op': 'nunique', 'target': 'c4'}, '1cc4799041d9235eb7e6e2d7': {'keys': ['c0', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c4'}, '1d744db9aa7d81c878b323f9': {'keys': ['c0', 'c1', 'c3', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, '1f3f6c91d74d033ebeb95d4b': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c2'}, '20b893924c6511b4bc506fa1': {'keys': ['c0', 'c3'], 'mode': 'std', 'n': 10, 'op': 'roll', 'target': 'c2'}, '211d62227983ccf2d3cf2044': {'keys': ['c0', 'c4'], 'op': 'nunique', 'target': 'h'}, '23ed9817da6589bd213a3520': {'den': {'keys': ['c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '25a1b27b2f7f9db90dd2ab10': {'keys': ['c0', 'c2', 'c3'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, '25a85f8ce269be46a380573d': {'den': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '27372c6edb08e7ce3c48c628': {'den': {'keys': ['c0', 'c1', 'c2', 'c4'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c2', 'c3', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '29eb421d2ec82529b4c44caa': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 5, 'op': 'lag', 'target': 'h'}, '2b3960bfaa7d2848c5e7abd3': {'keys': ['c0', 'c3'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, '2e44e67b90f1147972088faa': {'den': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3'], 'op': 'nunique', 'target': 'h'}, 'op': 'ratio'}, '2fa237dd4645a07b9b06a38e': {'keys': ['c0', 'c1', 'c2'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, '3092c352d84e53078229ed7a': {'den': {'keys': ['c3'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '327baced0a895d9303764bec': {'keys': ['c0'], 'op': 'cumcount'}, '355674b1a00d8fcea92dc26c': {'den': {'keys': ['c3', 'c4'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c3', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '35a75c95ddaddc81b5f0abff': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'c4'}, '362145e140f7a3a2ac5aff17': {'keys': ['c0', 'c4'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'h'}, '372774115e97889fe0282725': {'keys': ['c0', 'c2', 'c3'], 'mode': 'std', 'n': 20, 'op': 'roll', 'target': 'h'}, '37f13cc6e384c9a5305de60e': {'keys': ['c0', 'c1', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, '394d0651ec006a5f7609c6d1': {'keys': ['c1', 'c4'], 'mode': 'min', 'n': 16, 'op': 'roll', 'target': 'c0'}, '395f85a11983b616f2c290ad': {'keys': ['c1', 'h'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, '39a4e3b2e045c04414ac55d6': {'keys': ['c1', 'c4'], 'op': 'nunique', 'target': 'c2'}, '3b3a8faba88d940fdaae6359': {'keys': ['c0', 'c1', 'c2'], 'op': 'nunique', 'target': 'c4'}, '3bd3c00849f560cc083d6dae': {'den': {'keys': ['c4'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '3c6c68ceb5d0abaf16b671ea': {'keys': ['c1', 'c3'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'h'}, '3e85fb4161b099d192fac373': {'keys': ['c1', 'c3', 'c4'], 'op': 'cumcount'}, '407706c2a1a553eebd7948fa': {'keys': ['c0', 'c2'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, '40d92abbe49bb94b331dab5c': {'keys': ['c1', 'c4'], 'mode': 'prev', 'n': 10, 'op': 'lag', 'target': 'h'}, '429d0aebe808dd95b2a76b74': {'keys': ['c2', 'c3', 'c4'], 'op': 'nunique', 'target': 'c1'}, '42b5acfa0d3da47fb9c346c8': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'h'}, '42d051fd6bbc5cbb18c4b845': {'keys': ['c1', 'c3'], 'mode': 'min', 'n': 10, 'op': 'roll', 'target': 'h'}, '44ccd527ee6e41c0843f63c5': {'keys': ['c0', 'c3'], 'op': 'nunique', 'target': 'c2'}, '45ee810a827589692137959d': {'keys': ['c0', 'c2'], 'op': 'nunique', 'target': 'h'}, '4738a20dbd193557d1516c6c': {'den': {'keys': ['h'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, '477b6ea51edd898e905ed3c8': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, '4916c3f25fa74b09e832690a': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '496213ec9c44295c509fd49f': {'keys': ['c0', 'c1', 'c2'], 'op': 'cumcount'}, '4970c4ffabd0c3e1e5d7625d': {'keys': ['c0', 'c1'], 'mode': 'max', 'n': 5, 'op': 'roll', 'target': 'h'}, '4a041e5013da58aa49197ca0': {'keys': ['c0', 'c1', 'c4'], 'op': 'cumcount'}, '4be85b7da95755412bb748d0': {'keys': ['c0', 'c3'], 'mode': 'std', 'n': 8, 'op': 'roll', 'target': 'h'}, '4c158bf5ab0b50e3ebd19491': {'den': {'keys': ['c0', 'c1', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c2'], 'op': 'nunique', 'target': 'c3'}, 'op': 'ratio'}, '4d1a40e964b8d801f9037ead': {'den': {'keys': ['c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '4e4d7cc7828ab040e0c63283': {'keys': ['c0', 'h'], 'op': 'nunique', 'target': 'c3'}, '4ebbe762bdc39b95059a121d': {'keys': ['c0', 'c2', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c4'}, '4f131a62698efa5e0107fbb0': {'keys': ['c0', 'c4'], 'mode': 'std', 'n': 3, 'op': 'roll', 'target': 'c2'}, '513b1b6896e827789db1a0fb': {'keys': ['c0', 'h'], 'op': 'nunique', 'target': 'c2'}, '525ebdf9651c925b72b00cb6': {'keys': ['c0', 'c3'], 'op': 'nunique', 'target': 'c1'}, '5263dd01ef7fc2ff9eae1ae6': {'keys': ['c0', 'c1'], 'mode': 'max', 'n': 8, 'op': 'roll', 'target': 'c2'}, '5273e9636471bba41daec4d9': {'keys': ['c1', 'c2'], 'mode': 'max', 'n': 5, 'op': 'roll', 'target': 'h'}, '52fd2c8ea780d4afb97af23f': {'den': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, '5495cc8401e65f9b51420562': {'keys': ['c0', 'c3'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'c1'}, '54aa8292d2a265aab2cff860': {'keys': ['c1', 'c3'], 'op': 'nunique', 'target': 'c2'}, '54c9d82f29b6f5d183a1d92c': {'keys': ['c0', 'h'], 'op': 'cumcount'}, '58c05fd33a69e88c2ced4519': {'keys': ['c0', 'c3'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'c1'}, '5a901ae1d8263be3b96a1835': {'den': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '5ba333deac42ddbeacac7eda': {'den': {'keys': ['c0', 'c2', 'c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'c3'], 'op': 'nunique', 'target': 'c4'}, 'op': 'ratio'}, '5cf655a91e6d454621977077': {'keys': ['c0', 'c1'], 'mode': 'min', 'n': 4, 'op': 'roll', 'target': 'c3'}, '5d873a3c50feec7d55113681': {'den': {'keys': ['c2'], 'op': 'cumcount'}, 'num': {'keys': ['c2', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '5fa7e640e46d93e4a540f2af': {'keys': ['c0', 'c2', 'c3'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c1'}, '6075b2bae315e8b9c6f875cf': {'keys': ['c0', 'c3'], 'mode': 'max', 'n': 32, 'op': 'roll', 'target': 'c1'}, '62ffdd382c96df648f94d62a': {'keys': ['c0'], 'op': 'nunique', 'target': 'c1'}, '63b1af84fbce8209e21673d4': {'den': {'keys': ['c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '67e40894c17c60f6727e72d2': {'keys': ['c0', 'c2'], 'mode': 'min', 'n': 5, 'op': 'roll', 'target': 'h'}, '67e78a77c53b2ac1787fc7d5': {'den': {'keys': ['c1', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c2', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '6932b226f8c7bc6fbf4aa61d': {'keys': ['c1', 'c2', 'c4'], 'mode': 'max', 'n': 8, 'op': 'roll', 'target': 'h'}, '69e609d89a4f1e59eefe4577': {'keys': ['c0', 'c2', 'c4'], 'op': 'nunique', 'target': 'c1'}, '7208fea7d72718507710915f': {'keys': ['c0', 'c2', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c1'}, '73530a04b67ad26f450aba52': {'keys': ['c0', 'c1'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, '736eec9c616ecb016fd12e62': {'keys': ['c0', 'c4'], 'mode': 'min', 'n': 3, 'op': 'roll', 'target': 'c2'}, '76e7168e59b546fbaafe7422': {'keys': ['c0', 'c2', 'c3'], 'mode': 'std', 'n': 10, 'op': 'roll', 'target': 'h'}, '771aa1c1309af6da96e2abc1': {'keys': ['c1', 'c2', 'c4'], 'mode': 'std', 'n': 20, 'op': 'roll', 'target': 'h'}, '778f290a8a603f6dac0128d5': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c4'}, '77ac36fe699895b09dfff99a': {'keys': ['c0', 'c2', 'c4'], 'mode': 'max', 'n': 10, 'op': 'roll', 'target': 'c3'}, '793d752c191bb591c02c42d6': {'keys': ['c1', 'c2', 'c3', 'c4'], 'mode': 'sum', 'n': 3, 'op': 'roll', 'target': 'h'}, '79f782fb94cd4fb213e3b4bd': {'keys': ['c0', 'c2'], 'mode': 'mean', 'n': 3, 'op': 'roll', 'target': 'h'}, '7b6b38519a2dde798063f4e0': {'den': {'keys': ['c0'], 'op': 'nunique', 'target': 'c1'}, 'num': {'keys': ['c0'], 'op': 'nunique', 'target': 'c4'}, 'op': 'ratio'}, '7d131aa1c9dbe7369293367f': {'keys': ['c0', 'c2'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'h'}, '7e3b949f403004efeef014a3': {'keys': ['c0', 'c2'], 'mode': 'sum', 'n': 8, 'op': 'roll', 'target': 'c4'}, '7ec1db3bc1902ca67a68ffe1': {'den': {'keys': ['c0'], 'op': 'nunique', 'target': 'c1'}, 'num': {'keys': ['c0', 'c3'], 'op': 'nunique', 'target': 'c1'}, 'op': 'ratio'}, '7fd6b4560e027b03f5c06445': {'keys': ['c1', 'c4', 'h'], 'op': 'nunique', 'target': 'c2'}, '7fdf172ffb6106a55045f85b': {'keys': ['c1', 'c2', 'c3'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'c0'}, '8025853947081919d4bcf0ea': {'keys': ['c3', 'c4'], 'mode': 'max', 'n': 8, 'op': 'roll', 'target': 'c1'}, '829f38cd857db8571db85c93': {'keys': ['c0', 'c3'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'h'}, '82e05e6ec386c53fbd4fc082': {'den': {'keys': ['c1', 'c4'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c3', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '8301e8be7311e99115720ff3': {'keys': ['c0', 'h'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'c4'}, '83d8504dfcd310737d4ca856': {'keys': ['c1', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, '85aeae2c2748d709174d62e5': {'den': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3'], 'op': 'nunique', 'target': 'c4'}, 'op': 'ratio'}, '85b85a1768bc37ee15e76a5e': {'den': {'keys': ['h'], 'op': 'cumcount'}, 'num': {'keys': ['c3', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, '87ed32320895de591df300e7': {'keys': ['c1', 'c3'], 'mode': 'std', 'n': 3, 'op': 'roll', 'target': 'h'}, '8877fa3ef2052b9973f5d421': {'den': {'keys': ['c1'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '893283a6a0a4c2c74590177b': {'den': {'keys': ['c4'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, '8c93b528fe6af172cf503462': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c2'], 'op': 'cumcount'}, 'op': 'ratio'}, '8e41bd5ad47a144a333cd043': {'den': {'keys': ['c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'op': 'ratio'}, '8ec99793b58457e986481ab1': {'keys': ['c1', 'c3', 'c4'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'c2'}, '8f5dd6ef09b186e34f671ae4': {'keys': ['c0', 'c2'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c3'}, '9249f8edfb6af27f000c4235': {'keys': ['c0', 'c1'], 'mode': 'min', 'n': 8, 'op': 'roll', 'target': 'c2'}, '92d10e6f0d70932448d2b332': {'keys': ['c2', 'c3', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c1'}, '94a7f948768071023596a7ab': {'keys': ['c0', 'h'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'c2'}, '9662584e6a10ef55a552ca23': {'keys': ['c0', 'h'], 'mode': 'min', 'n': 32, 'op': 'roll', 'target': 'c3'}, '9666c8327f7072c971b53d27': {'keys': ['c0', 'c2'], 'mode': 'max', 'n': 32, 'op': 'roll', 'target': 'c4'}, '9711cdce05200c16f768316d': {'keys': ['c0', 'c1'], 'mode': 'mean', 'n': 3, 'op': 'roll', 'target': 'h'}, '980fdb4bb44d77e1cd46f111': {'keys': ['c0', 'c1'], 'mode': 'max', 'n': 4, 'op': 'roll', 'target': 'c3'}, '9a23949edd4163e17ef43992': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, '9ac822ca11fe8ba03803a79c': {'keys': ['c0', 'c3', 'c4', 'h'], 'op': 'cumcount'}, '9b066c76d035c60d054a999e': {'keys': ['c1', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, '9bbd2a51c20742e41be9bc0e': {'keys': ['c0', 'c1'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'c4'}, '9be5371753d0d871d2256eac': {'keys': ['c0', 'c1', 'c4'], 'mode': 'min', 'n': 10, 'op': 'roll', 'target': 'h'}, '9d0b3219a99902850cc5eef8': {'keys': ['c1', 'c4'], 'mode': 'std', 'n': 20, 'op': 'roll', 'target': 'h'}, '9f43d388a4a8e419260e3056': {'keys': ['c1', 'h'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'c2'}, 'a17788c0c12697534730c44e': {'keys': ['c0', 'c4'], 'op': 'nunique', 'target': 'c2'}, 'a2be5212e434a1c5ad0b6ada': {'keys': ['c0', 'c2'], 'op': 'nunique', 'target': 'c4'}, 'a36b9883382b67375442a441': {'keys': ['c0', 'c1'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'c3'}, 'a415abcd90cdbc58f929c83e': {'keys': ['c1', 'c3'], 'op': 'nunique', 'target': 'c4'}, 'a45e10a8dfd2a921cba65246': {'den': {'keys': ['c0', 'h'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, 'a748768c7bdf98c8c16b9b73': {'keys': ['c0', 'c1'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'c2'}, 'a7a744d13eec194a19722e2b': {'keys': ['c1', 'c3'], 'op': 'nunique', 'target': 'h'}, 'a7c231ce619394b9b23bfbfa': {'den': {'keys': ['c1', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c2'], 'op': 'cumcount'}, 'op': 'ratio'}, 'a88ed96d027abd3dff3e6a7d': {'den': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, 'aa4a40b783a46767c24bcc4c': {'keys': ['c0', 'c2', 'c3', 'h'], 'op': 'cumcount'}, 'aab954cd890fc2501ede0242': {'keys': ['c0', 'c1'], 'mode': 'std', 'n': 3, 'op': 'roll', 'target': 'h'}, 'ac4bc7bb2b61c80734dbed47': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'af4d6a7f456ab957a315b7e0': {'keys': ['c1', 'c4', 'h'], 'op': 'cumcount'}, 'b067830030719ea260411a75': {'keys': ['c0', 'c2'], 'op': 'nunique', 'target': 'c1'}, 'b164e161767f8fd3eb465515': {'keys': ['c2', 'c3'], 'op': 'nunique', 'target': 'h'}, 'b3cf4d683b127b244a6a539c': {'keys': ['c0', 'c2', 'c3'], 'mode': 'prev', 'n': 5, 'op': 'lag', 'target': 'h'}, 'b40d447a7d0282efa8692e9f': {'keys': ['c0', 'h'], 'mode': 'max', 'n': 4, 'op': 'roll', 'target': 'c2'}, 'b5bfa59f2111269e77adbd07': {'keys': ['c0', 'c2'], 'mode': 'min', 'n': 5, 'op': 'roll', 'target': 'c1'}, 'b610791a0c1cd90dbc8c0fa0': {'keys': ['c1', 'c4'], 'mode': 'mean', 'n': 20, 'op': 'roll', 'target': 'h'}, 'b63ce9c51b4012942ec18244': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0'], 'op': 'nunique', 'target': 'c1'}, 'op': 'ratio'}, 'b7c2effe430cd3bb571745dd': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0'], 'op': 'nunique', 'target': 'c3'}, 'op': 'ratio'}, 'b865d05625fdd740eb8c8d61': {'keys': ['c0', 'c2', 'c3', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, 'ba237cc58c7143d48d90e049': {'keys': ['c0', 'c2', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, 'ba677359db827ffdd72dcd82': {'den': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, 'bb01d496aa7c63d639970f17': {'keys': ['c0', 'c1'], 'mode': 'std', 'n': 10, 'op': 'roll', 'target': 'c3'}, 'bc9f4106f4c753b32f1fb6ca': {'keys': ['c0', 'c2', 'c3'], 'mode': 'mean', 'n': 50, 'op': 'roll', 'target': 'c1'}, 'bcb66f7339e86bfedb134bf1': {'keys': ['c0', 'c1', 'c2'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, 'bea99f6d1f12f93fc16b4083': {'keys': ['c1', 'c4'], 'mode': 'min', 'n': 10, 'op': 'roll', 'target': 'h'}, 'beb9d3dd8a9f2b9607edf257': {'keys': ['c1', 'c2', 'c4'], 'mode': 'mean', 'n': 8, 'op': 'roll', 'target': 'h'}, 'c0617b86c64d9f0f02fb846d': {'keys': ['c0', 'c2', 'c3'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'h'}, 'c42d6b49f71a80cd1c73cc3f': {'keys': ['c0', 'c1', 'c2', 'c4'], 'op': 'cumcount'}, 'c5771519f25b7424957103bf': {'keys': ['c2', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c1'}, 'c5e3bcf565a86fd95499f5b0': {'keys': ['c0', 'c1', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c3'}, 'c5e4cfd2b19466afa5179a4b': {'keys': ['c1', 'c2', 'c3'], 'mode': 'mean', 'n': 5, 'op': 'roll', 'target': 'h'}, 'c6d084537a3191f157e06914': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'ca802a73a7cd016a8738f1dc': {'keys': ['c0', 'c1'], 'mode': 'std', 'n': 50, 'op': 'roll', 'target': 'c2'}, 'ca9f54f9c4629ad088d79077': {'den': {'keys': ['c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'op': 'ratio'}, 'cc296bd4b6d62ad0ebb60cf4': {'keys': ['c0', 'c4'], 'mode': 'max', 'n': 5, 'op': 'roll', 'target': 'h'}, 'cc425bc4aa5f697a84118400': {'keys': ['c0', 'c3'], 'op': 'nunique', 'target': 'c4'}, 'cde1643cbe8396b9062833b2': {'den': {'keys': ['c0', 'h'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, 'cef915efd1d0e22083460169': {'keys': ['c0', 'c2', 'h'], 'op': 'cumcount'}, 'cf9fb95f91f714da9024bb09': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'op': 'ratio'}, 'd0240285ecb4f47d9f656abc': {'keys': ['c0', 'h'], 'mode': 'min', 'n': 16, 'op': 'roll', 'target': 'c3'}, 'd0939c75c4e7141903056a79': {'keys': ['c0', 'c3'], 'mode': 'min', 'n': 8, 'op': 'roll', 'target': 'h'}, 'd0a92ce80d0ca3c9f19304b5': {'keys': ['c0', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, 'd218bc1de77259587e653e42': {'keys': ['c2', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, 'd26085867852abf008898ebd': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c3'}, 'd2b2490864d34768d4a04575': {'keys': ['c3', 'c4'], 'op': 'nunique', 'target': 'c2'}, 'd404267ca0baca334c7eb270': {'keys': ['c0', 'h'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'c4'}, 'd4dbee1d25877729705ee1df': {'den': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'c4'}, 'op': 'ratio'}, 'd4e3b9b663436e6d2f7fc25b': {'keys': ['c0', 'c1', 'h'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, 'd55652677c739c67e296476e': {'keys': ['c0', 'c1', 'h'], 'op': 'nunique', 'target': 'c2'}, 'd5ec7aecc110fb9634485bf8': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'c3'}, 'd82a82eafe4fe4aab2c7cce4': {'den': {'keys': ['c0', 'c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'op': 'ratio'}, 'd9334bdaf54d6020998cf77d': {'keys': ['c0', 'h'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c3'}, 'da19160f6acea656ddff6bfe': {'keys': ['c0', 'c3', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'h'}, 'db9accc3267ffd0eb23ecbde': {'keys': ['c0', 'c1', 'c4'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'h'}, 'dbf738dde011dd68556da263': {'keys': ['c0', 'c2'], 'mode': 'mean', 'n': 20, 'op': 'roll', 'target': 'h'}, 'decd431a6ca21bcbc0fee812': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c3'}, 'df4570b1c44c3a43f119c023': {'den': {'keys': ['c2', 'h'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'h'], 'op': 'cumcount'}, 'op': 'ratio'}, 'dffdb817259ad69f3d344f4a': {'keys': ['c0', 'c1', 'c4', 'h'], 'op': 'cumcount'}, 'e01597aef68935eb4721c59c': {'keys': ['c0', 'c2', 'c3'], 'mode': 'max', 'n': 3, 'op': 'roll', 'target': 'c1'}, 'e0d8a8d716bfcc1b9fb8eeeb': {'den': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c2'], 'op': 'cumcount'}, 'op': 'ratio'}, 'e10a7c6a2de31c11e9bfa7b7': {'keys': ['c0', 'c4'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'c1'}, 'e2e113bd63f446bc5ab5ce35': {'keys': ['c0', 'c4'], 'op': 'cumcount'}, 'e5c2fac7d3bd70892ca12958': {'den': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'h'}, 'op': 'ratio'}, 'e6665d243694f13be766cfee': {'keys': ['c0', 'c1'], 'mode': 'max', 'n': 8, 'op': 'roll', 'target': 'c4'}, 'e89df1831a3fef822366bd0c': {'keys': ['c0', 'c2', 'c3'], 'mode': 'mean', 'n': 20, 'op': 'roll', 'target': 'h'}, 'eac1d5770400e1c12718896d': {'keys': ['c0', 'c4'], 'mode': 'min', 'n': 20, 'op': 'roll', 'target': 'h'}, 'ebe55f30e8d44a8a98fafa15': {'den': {'keys': ['c0', 'c2', 'c4'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'c4'], 'op': 'nunique', 'target': 'c1'}, 'op': 'ratio'}, 'ec7da80c90f2414f43177cef': {'keys': ['c0', 'h'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, 'edb3380bd03e786bc0e1c140': {'keys': ['c0', 'c3'], 'mode': 'min', 'n': 10, 'op': 'roll', 'target': 'h'}, 'ee3c29bf985776a181bb9973': {'keys': ['c0', 'c2', 'c3'], 'op': 'nunique', 'target': 'c1'}, 'ee589958ffa5acf3ea62fc11': {'keys': ['c1', 'c3', 'c4'], 'mode': 'prev', 'n': 3, 'op': 'lag', 'target': 'h'}, 'f02ad353681082c8a72a39ff': {'keys': ['c0', 'c3'], 'mode': 'sum', 'n': 10, 'op': 'roll', 'target': 'h'}, 'f10e6f76d9942401a48f79f9': {'keys': ['c0', 'c2', 'c3'], 'mode': 'min', 'n': 10, 'op': 'roll', 'target': 'h'}, 'f13aeac42369f350223bec0b': {'den': {'keys': ['c0', 'c2', 'c3'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2', 'c3'], 'op': 'nunique', 'target': 'c1'}, 'op': 'ratio'}, 'f2a859ca6a80c7a2c9c38914': {'keys': ['c0', 'c4'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c1'}, 'f502ebc1302919c51165e483': {'keys': ['c0', 'c3'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'h'}, 'f54bcd3479430b3f9f3777f6': {'keys': ['c0', 'c2', 'c3'], 'op': 'cumcount'}, 'f5739cd7f833c8bd14bdbd55': {'keys': ['c0', 'c2'], 'mode': 'std', 'n': 20, 'op': 'roll', 'target': 'c3'}, 'f757676d70cafd1cc59369da': {'den': {'keys': ['c0', 'c1'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c1', 'c3'], 'op': 'cumcount'}, 'op': 'ratio'}, 'f78d7724f58355e3def836a1': {'keys': ['c0', 'c3', 'c4'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, 'f8037058394f8766c9e8d253': {'keys': ['c0', 'c4'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'c2'}, 'f81a7a9c0b8c01d7336e3f49': {'den': {'keys': ['c0'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c2'], 'op': 'cumcount'}, 'op': 'ratio'}, 'f85fc89462b62fa43e6df8b4': {'keys': ['c0', 'c1', 'h'], 'mode': 'min', 'n': 3, 'op': 'roll', 'target': 'c2'}, 'f8b0e1cc82105aa0acce48d0': {'keys': ['c0', 'c1'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c2'}, 'f9344fa0c765ff26a29cd307': {'keys': ['c0', 'c2'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, 'f9c4e1bcef00ead6497bb81d': {'keys': ['c0', 'c2', 'c3'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'c1'}, 'fa5955f35b781421efdad267': {'keys': ['c1', 'c2', 'c3'], 'mode': 'mean', 'n': 10, 'op': 'roll', 'target': 'h'}, 'fae5b7c7c3d3ab411eafb482': {'keys': ['c0', 'c1', 'c4'], 'mode': 'std', 'n': 10, 'op': 'roll', 'target': 'c2'}, 'fb30f07d97cf8ede760270bc': {'keys': ['c0', 'h'], 'mode': 'prev', 'n': 2, 'op': 'lag', 'target': 'c2'}, 'fbc76e202705f894924c16c6': {'keys': ['c0', 'c3'], 'mode': 'prev', 'n': 1, 'op': 'lag', 'target': 'c1'}, 'fc8e60a3db2a16032fd6e283': {'keys': ['c1', 'c2', 'c3'], 'mode': 'std', 'n': 5, 'op': 'roll', 'target': 'h'}, 'fc97d164719ea1ec3dc68cfb': {'den': {'keys': ['c0', 'c4'], 'op': 'cumcount'}, 'num': {'keys': ['c0', 'c3', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, 'fcf3c026d497b9c4057a24a9': {'keys': ['c3', 'c4'], 'op': 'nunique', 'target': 'c1'}, 'fd2179999bf84b5a020bb719': {'keys': ['c0', 'h'], 'mode': 'min', 'n': 5, 'op': 'roll', 'target': 'c3'}, 'fe99b88ff6e687169ea69d60': {'den': {'keys': ['c2', 'c4'], 'op': 'cumcount'}, 'num': {'keys': ['c1', 'c2', 'c4'], 'op': 'cumcount'}, 'op': 'ratio'}, 'ff3e4e91d8d785be4783296d': {'keys': ['c2', 'c4'], 'op': 'nunique', 'target': 'c1'}}, 'scores': {'039cdc4e872a34507cb5ef08': 0.0034899736520266345, '0516ab67157438d255458edb': 0.0034120475197640943, '07fcb90e6834a8fbe8f465db': 0.003082237778240682, '082fbebfb975e3cbc796a806': 0.003929999516184224, '08994720efe93655c2323a4e': 0.003923630144736623, '08b13c6717157c147d5e61e0': 0.0024709473230589696, '091251bca6ea091d0b99d5ca': 0.004055460404316924, '0967ba11fbf7a80d7a574c0b': 0.003431919515135773, '097b9ab5199f93ccb1181f88': 0.0032875661242423027, '0a2d35f44fa659ee5791fa68': 0.004731184635054397, '0b4e0ba23e8942fa84865753': 0.002528961623143533, '0b4fd88609721ecb8ba8c383': 0.0025929510334986583, '0c4dc7bae9b3226dc8e0b877': 0.004990001902071994, '0e089fcf99146f7c4b25c828': 0.0032796837755295627, '0ed41ffa7f9b21c167e13884': 0.004456142288549958, '0fdef9bc5ff8ff8f34894e65': 0.002521857118877313, '109774fe31efbf665e3910b8': 0.0028581964004512628, '10eeede65a1cbb81e4a89a92': 0.004562746403841023, '1231335a8f8f8dfa08e2fcca': 0.0028625217741105047, '1255621644050cf9b9414354': 0.003281224679628436, '15733ed156a7a74989266da1': 0.0028272238995120658, '15957acc6288863ed5204d9b': 0.003464506844144566, '15d90083877b893860db9fb3': 0.002327991916588057, '1633e9bb6b72521fcc070388': 0.0039011239918784746, '16a0fbd6409846ab6bb05a73': 0.00249066654222474, '173ca41bf30deab13d0fee97': 0.0049337888827386545, '1a4e98953f2d2b3f28999da2': 0.005708222970081667, '1b3df36d95a5fd7476e90c43': 0.003127466927604572, '1b5cc7e79d1d863c29430c1c': 0.004084812327544207, '1b6a8be35405a6162127f71a': 0.004810704650261677, '1ba35fe7643c84249f41ceec': 0.003237451832485805, '1c38594fca27b5ed78e532b8': 0.007906212191918893, '1cc4799041d9235eb7e6e2d7': 0.004053340839803465, '1d744db9aa7d81c878b323f9': 0.002387500302256762, '1f3f6c91d74d033ebeb95d4b': 0.005351755834059779, '20b893924c6511b4bc506fa1': 0.003945826638296124, '211d62227983ccf2d3cf2044': 0.0031546064706665655, '23ed9817da6589bd213a3520': 0.004689090683422936, '25a1b27b2f7f9db90dd2ab10': 0.003609864368972371, '25a85f8ce269be46a380573d': 0.0032290442128928287, '27372c6edb08e7ce3c48c628': 0.0026712775872687056, '29eb421d2ec82529b4c44caa': 0.003226206353798, '2b3960bfaa7d2848c5e7abd3': 0.003447751565512469, '2e44e67b90f1147972088faa': 0.004702737048400962, '2fa237dd4645a07b9b06a38e': 0.003139712844028142, '3092c352d84e53078229ed7a': 0.0028546328543780364, '327baced0a895d9303764bec': 0.006136720391019201, '355674b1a00d8fcea92dc26c': 0.002326231294020764, '35a75c95ddaddc81b5f0abff': 0.004537197868902276, '362145e140f7a3a2ac5aff17': 0.002883257858560917, '372774115e97889fe0282725': 0.0028789468590070255, '37f13cc6e384c9a5305de60e': 0.004451490006664893, '394d0651ec006a5f7609c6d1': 0.002395575674670525, '395f85a11983b616f2c290ad': 0.002136960877194949, '39a4e3b2e045c04414ac55d6': 0.0029810050607932403, '3b3a8faba88d940fdaae6359': 0.0027495351453330485, '3bd3c00849f560cc083d6dae': 0.002659452216100311, '3c6c68ceb5d0abaf16b671ea': 0.002718580304008955, '3e85fb4161b099d192fac373': 0.0022723501652720524, '407706c2a1a553eebd7948fa': 0.0024274122646887886, '40d92abbe49bb94b331dab5c': 0.0029332468902562026, '429d0aebe808dd95b2a76b74': 0.002513960806747706, '42b5acfa0d3da47fb9c346c8': 0.004064392062723798, '42d051fd6bbc5cbb18c4b845': 0.0029541119309667296, '44ccd527ee6e41c0843f63c5': 0.004570321968075608, '45ee810a827589692137959d': 0.004250399968312668, '4738a20dbd193557d1516c6c': 0.004007002420191141, '477b6ea51edd898e905ed3c8': 0.0037585636679614565, '4916c3f25fa74b09e832690a': 0.005633234494273998, '496213ec9c44295c509fd49f': 0.003000275807870212, '4970c4ffabd0c3e1e5d7625d': 0.0037585636679614565, '4a041e5013da58aa49197ca0': 0.0015258494822979474, '4be85b7da95755412bb748d0': 0.003923379624614087, '4c158bf5ab0b50e3ebd19491': 0.004180820263023133, '4d1a40e964b8d801f9037ead': 0.005304288841829541, '4e4d7cc7828ab040e0c63283': 0.00393744119589412, '4ebbe762bdc39b95059a121d': 0.0038418443598299268, '4f131a62698efa5e0107fbb0': 0.0034088950731056, '513b1b6896e827789db1a0fb': 0.00419822401915293, '525ebdf9651c925b72b00cb6': 0.005413390355261893, '5263dd01ef7fc2ff9eae1ae6': 0.0037768734034203666, '5273e9636471bba41daec4d9': 0.0021357378461696053, '52fd2c8ea780d4afb97af23f': 0.0032594532489006456, '5495cc8401e65f9b51420562': 0.0033745750483629156, '54aa8292d2a265aab2cff860': 0.0026782424573683628, '54c9d82f29b6f5d183a1d92c': 0.005445838050103569, '58c05fd33a69e88c2ced4519': 0.003489968723761838, '5a901ae1d8263be3b96a1835': 0.0048237353928400895, '5ba333deac42ddbeacac7eda': 0.00225348764278821, '5cf655a91e6d454621977077': 0.00373774667783211, '5d873a3c50feec7d55113681': 0.002758841351857888, '5fa7e640e46d93e4a540f2af': 0.004870904635744355, '6075b2bae315e8b9c6f875cf': 0.00472780384546434, '62ffdd382c96df648f94d62a': 0.005234175241196293, '63b1af84fbce8209e21673d4': 0.0029051705662108684, '67e40894c17c60f6727e72d2': 0.003921940982007821, '67e78a77c53b2ac1787fc7d5': 0.002783946753661448, '6932b226f8c7bc6fbf4aa61d': 0.0024417539256798015, '69e609d89a4f1e59eefe4577': 0.0026698303201992957, '7208fea7d72718507710915f': 0.003767766380927573, '73530a04b67ad26f450aba52': 0.003289429829679613, '736eec9c616ecb016fd12e62': 0.0035995047458659, '76e7168e59b546fbaafe7422': 0.003704221746462455, '771aa1c1309af6da96e2abc1': 0.003359912639477103, '778f290a8a603f6dac0128d5': 0.004254701932714489, '77ac36fe699895b09dfff99a': 0.0031144788966535053, '793d752c191bb591c02c42d6': 0.002664003057870068, '79f782fb94cd4fb213e3b4bd': 0.0030365716560722955, '7b6b38519a2dde798063f4e0': 0.006690969878396125, '7d131aa1c9dbe7369293367f': 0.003873721197343305, '7e3b949f403004efeef014a3': 0.0023123500150913356, '7ec1db3bc1902ca67a68ffe1': 0.004325440601588237, '7fd6b4560e027b03f5c06445': 0.003351863140452993, '7fdf172ffb6106a55045f85b': 0.002103201853251968, '8025853947081919d4bcf0ea': 0.003961758075344268, '829f38cd857db8571db85c93': 0.0044142701088299985, '82e05e6ec386c53fbd4fc082': 0.004065212208109181, '8301e8be7311e99115720ff3': 0.0032254901126602675, '83d8504dfcd310737d4ca856': 0.002242635603899701, '85aeae2c2748d709174d62e5': 0.003098820156919202, '85b85a1768bc37ee15e76a5e': 0.001859392795027115, '87ed32320895de591df300e7': 0.0023991047228907325, '8877fa3ef2052b9973f5d421': 0.004440561579673319, '893283a6a0a4c2c74590177b': 0.0031034338340639733, '8c93b528fe6af172cf503462': 0.004360516704274731, '8e41bd5ad47a144a333cd043': 0.005413978461517144, '8ec99793b58457e986481ab1': 0.0028242422993631777, '8f5dd6ef09b186e34f671ae4': 0.004192929009412372, '9249f8edfb6af27f000c4235': 0.0039680761107008244, '92d10e6f0d70932448d2b332': 0.003421161113276616, '94a7f948768071023596a7ab': 0.003707102727873224, '9662584e6a10ef55a552ca23': 0.002952946807051715, '9666c8327f7072c971b53d27': 0.0037490204940419103, '9711cdce05200c16f768316d': 0.0035266428162803454, '980fdb4bb44d77e1cd46f111': 0.0036660482294064156, '9a23949edd4163e17ef43992': 0.005180921644820424, '9ac822ca11fe8ba03803a79c': 0.002488972861919847, '9b066c76d035c60d054a999e': 0.003051554812853019, '9bbd2a51c20742e41be9bc0e': 0.0035195851305287462, '9be5371753d0d871d2256eac': 0.003142452548517527, '9d0b3219a99902850cc5eef8': 0.003365420796666463, '9f43d388a4a8e419260e3056': 0.002449872831098543, 'a17788c0c12697534730c44e': 0.00465791653431924, 'a2be5212e434a1c5ad0b6ada': 0.006405046334103437, 'a36b9883382b67375442a441': 0.00335735158458339, 'a415abcd90cdbc58f929c83e': 0.00356665704020509, 'a45e10a8dfd2a921cba65246': 0.0028757808596205914, 'a748768c7bdf98c8c16b9b73': 0.003799670323896609, 'a7a744d13eec194a19722e2b': 0.002911884916187546, 'a7c231ce619394b9b23bfbfa': 0.002420138145978523, 'a88ed96d027abd3dff3e6a7d': 0.002519567939920253, 'aa4a40b783a46767c24bcc4c': 0.00368957124754965, 'aab954cd890fc2501ede0242': 0.003501119744042769, 'ac4bc7bb2b61c80734dbed47': 0.005208898582194199, 'af4d6a7f456ab957a315b7e0': 0.002517400735514541, 'b067830030719ea260411a75': 0.004819835492700597, 'b164e161767f8fd3eb465515': 0.0017004517405957431, 'b3cf4d683b127b244a6a539c': 0.004642109125266081, 'b40d447a7d0282efa8692e9f': 0.004435882192332374, 'b5bfa59f2111269e77adbd07': 0.0033610473724260403, 'b610791a0c1cd90dbc8c0fa0': 0.002843129052481852, 'b63ce9c51b4012942ec18244': 0.004578882774563309, 'b7c2effe430cd3bb571745dd': 0.003951279763196203, 'b865d05625fdd740eb8c8d61': 0.0030075733358377876, 'ba237cc58c7143d48d90e049': 0.005137192741371588, 'ba677359db827ffdd72dcd82': 0.002228113239869489, 'bb01d496aa7c63d639970f17': 0.004781002409551038, 'bc9f4106f4c753b32f1fb6ca': 0.003702654147596296, 'bcb66f7339e86bfedb134bf1': 0.003749047188808974, 'bea99f6d1f12f93fc16b4083': 0.0029594131010383107, 'beb9d3dd8a9f2b9607edf257': 0.0032231401517717195, 'c0617b86c64d9f0f02fb846d': 0.004429698862877918, 'c42d6b49f71a80cd1c73cc3f': 0.002452542307815553, 'c5771519f25b7424957103bf': 0.002008881437746912, 'c5e3bcf565a86fd95499f5b0': 0.002246825860968249, 'c5e4cfd2b19466afa5179a4b': 0.0026615155162582615, 'c6d084537a3191f157e06914': 0.00495942489437573, 'ca802a73a7cd016a8738f1dc': 0.0040538919840732435, 'ca9f54f9c4629ad088d79077': 0.003091400243711462, 'cc296bd4b6d62ad0ebb60cf4': 0.003426714446225887, 'cc425bc4aa5f697a84118400': 0.006059280924896604, 'cde1643cbe8396b9062833b2': 0.0037025272447801516, 'cef915efd1d0e22083460169': 0.003907968119492677, 'cf9fb95f91f714da9024bb09': 0.003908625221453854, 'd0240285ecb4f47d9f656abc': 0.004362876111004055, 'd0939c75c4e7141903056a79': 0.005009085375090261, 'd0a92ce80d0ca3c9f19304b5': 0.005145358465305172, 'd218bc1de77259587e653e42': 0.0015120059867311797, 'd26085867852abf008898ebd': 0.0033254726936265966, 'd2b2490864d34768d4a04575': 0.0032953540145481686, 'd404267ca0baca334c7eb270': 0.003589414945252334, 'd4dbee1d25877729705ee1df': 0.00350924604185876, 'd4e3b9b663436e6d2f7fc25b': 0.0027701533621191654, 'd55652677c739c67e296476e': 0.004103665814875979, 'd5ec7aecc110fb9634485bf8': 0.004092582968923675, 'd82a82eafe4fe4aab2c7cce4': 0.006216169767765289, 'd9334bdaf54d6020998cf77d': 0.0038563930079388298, 'da19160f6acea656ddff6bfe': 0.002582037801990067, 'db9accc3267ffd0eb23ecbde': 0.0031709847370483546, 'dbf738dde011dd68556da263': 0.0028122957750206234, 'decd431a6ca21bcbc0fee812': 0.002570674455638078, 'df4570b1c44c3a43f119c023': 0.0028152773751696225, 'dffdb817259ad69f3d344f4a': 0.0020524900093993326, 'e01597aef68935eb4721c59c': 0.004752304713463662, 'e0d8a8d716bfcc1b9fb8eeeb': 0.0041085604031092515, 'e10a7c6a2de31c11e9bfa7b7': 0.004023349063541293, 'e2e113bd63f446bc5ab5ce35': 0.002136978126121458, 'e5c2fac7d3bd70892ca12958': 0.003752541739176163, 'e6665d243694f13be766cfee': 0.0033700377593210984, 'e89df1831a3fef822366bd0c': 0.005038290682442548, 'eac1d5770400e1c12718896d': 0.004141824547137962, 'ebe55f30e8d44a8a98fafa15': 0.0029786678312551107, 'ec7da80c90f2414f43177cef': 0.0034108786996508433, 'edb3380bd03e786bc0e1c140': 0.005111916082369494, 'ee3c29bf985776a181bb9973': 0.004937770099245675, 'ee589958ffa5acf3ea62fc11': 0.003103165654326001, 'f02ad353681082c8a72a39ff': 0.0041688950944942516, 'f10e6f76d9942401a48f79f9': 0.004828618481788838, 'f13aeac42369f350223bec0b': 0.0041950580197663845, 'f2a859ca6a80c7a2c9c38914': 0.0037169025822466617, 'f502ebc1302919c51165e483': 0.0040874748225531166, 'f54bcd3479430b3f9f3777f6': 0.004532249069757466, 'f5739cd7f833c8bd14bdbd55': 0.003124923943014779, 'f757676d70cafd1cc59369da': 0.002919292508733462, 'f78d7724f58355e3def836a1': 0.002092601155863294, 'f8037058394f8766c9e8d253': 0.004149787390841153, 'f81a7a9c0b8c01d7336e3f49': 0.004053944552230293, 'f85fc89462b62fa43e6df8b4': 0.0029440574495834815, 'f8b0e1cc82105aa0acce48d0': 0.003900791334010667, 'f9344fa0c765ff26a29cd307': 0.0031430546181894226, 'f9c4e1bcef00ead6497bb81d': 0.004011260030210906, 'fa5955f35b781421efdad267': 0.0032955696261293133, 'fae5b7c7c3d3ab411eafb482': 0.002664447833759964, 'fb30f07d97cf8ede760270bc': 0.0039259916049098065, 'fbc76e202705f894924c16c6': 0.0038378352164895047, 'fc8e60a3db2a16032fd6e283': 0.002504673491904197, 'fc97d164719ea1ec3dc68cfb': 0.0031788149282929723, 'fcf3c026d497b9c4057a24a9': 0.0026980828297081816, 'fd2179999bf84b5a020bb719': 0.0024200884526427435, 'fe99b88ff6e687169ea69d60': 0.0027375689079315313, 'ff3e4e91d8d785be4783296d': 0.0025249200353937296}, 'plan_hash': '13c842476444018dd74965927ea64473c4a80fd664ef651e0805a41e6bf5fb8f'}
if __name__=="__main__": td_main()
