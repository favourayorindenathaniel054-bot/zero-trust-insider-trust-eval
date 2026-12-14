"""User-day behavioural feature extraction for the CMU CERT Insider Threat
Test Datasets (releases r4.2, r5.2, r6.2).

The extractor streams each log in chunks so that the 14 GB http.csv of r4.2
can be processed on a commodity laptop. Every feature is an aggregate over a
(user, calendar day) cell; per-user deviation features are added downstream.
"""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd

DATE_FMT = "%m/%d/%Y %H:%M:%S"
CHUNK = 2_000_000
WORK_START, WORK_END = 7, 19  # hours treated as the organisational working day
INTERNAL_DOMAIN = "dtaa.com"

URL_GROUPS = {
    "job": ("job", "career", "monster", "linkedin", "indeed", "careerbuilder",
            "simplyhired", "hotjobs", "craigslist", "recruit"),
    "leak": ("wikileaks",),
    "hack": ("keylog", "spyware", "hack", "exploit", "malware"),
    "cloud": ("dropbox", "drive.google", "box.com", "onedrive", "mega.", "4shared"),
}
FILE_GROUPS = {
    "exe": (".exe",),
    "arch": (".zip", ".rar", ".7z"),
    "doc": (".doc", ".pdf", ".txt", ".xls", ".ppt"),
}


def _read(path, usecols):
    header = pd.read_csv(path, nrows=0).columns.tolist()
    cols = [c for c in usecols if c in header]
    return pd.read_csv(path, usecols=cols, chunksize=CHUNK, dtype=str,
                       on_bad_lines="skip", engine="c")


def _stamp(df):
    ts = pd.to_datetime(df["date"], format=DATE_FMT, errors="coerce")
    df = df.assign(ts=ts).dropna(subset=["ts"])
    df["day"] = df["ts"].dt.normalize()
    h = df["ts"].dt.hour
    df["off"] = ((h < WORK_START) | (h >= WORK_END) | (df["ts"].dt.dayofweek >= 5)).astype(np.int32)
    df["hour"] = h + df["ts"].dt.minute / 60.0
    return df


def _accumulate(store, frame):
    store.append(frame)


def _sum(parts):
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).groupby(level=[0, 1]).sum()


def logon_features(root):
    sums, pcs, first, last = [], [], [], []
    for ch in _read(os.path.join(root, "logon.csv"), ["date", "user", "pc", "activity"]):
        ch = _stamp(ch)
        on = ch["activity"].str.lower().eq("logon")
        g = ch.assign(logon=on.astype(int), logoff=(~on).astype(int),
                      logon_off=(on & ch["off"].eq(1)).astype(int))
        sums.append(g.groupby(["user", "day"])[["logon", "logoff", "logon_off"]].sum())
        pcs.append(ch[["user", "day", "pc"]].drop_duplicates())
        first.append(ch[on].groupby(["user", "day"])["hour"].min())
        last.append(ch.groupby(["user", "day"])["hour"].max())
    f = _sum(sums)
    f["n_pc"] = pd.concat(pcs).drop_duplicates().groupby(["user", "day"]).size()
    f["first_hour"] = pd.concat(first).groupby(level=[0, 1]).min()
    f["last_hour"] = pd.concat(last).groupby(level=[0, 1]).max()
    return f


def device_features(root):
    parts = []
    path = os.path.join(root, "device.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    for ch in _read(path, ["date", "user", "activity"]):
        ch = _stamp(ch)
        con = ch["activity"].str.lower().eq("connect")
        g = ch.assign(usb=con.astype(int), usb_off=(con & ch["off"].eq(1)).astype(int))
        parts.append(g.groupby(["user", "day"])[["usb", "usb_off"]].sum())
    return _sum(parts)


def file_features(root):
    parts = []
    path = os.path.join(root, "file.csv")
    for ch in _read(path, ["date", "user", "filename", "activity", "to_removable_media"]):
        ch = _stamp(ch)
        name = ch["filename"].fillna("").str.lower()
        cols = {"file": 1, "file_off": ch["off"]}
        for k, exts in FILE_GROUPS.items():
            cols[f"file_{k}"] = np.logical_or.reduce([name.str.endswith(e) for e in exts]).astype(int)
        if "to_removable_media" in ch:
            cols["file_to_usb"] = ch["to_removable_media"].astype(str).str.lower().eq("true").astype(int)
        g = ch.assign(**cols)
        parts.append(g.groupby(["user", "day"])[list(cols)].sum())
    return _sum(parts)


def _external_count(series):
    def count(s):
        if not isinstance(s, str) or not s:
            return 0
        return sum(1 for a in s.split(";") if a and not a.strip().lower().endswith(INTERNAL_DOMAIN))
    return series.map(count)


def email_features(root):
    parts = []
    path = os.path.join(root, "email.csv")
    for ch in _read(path, ["date", "user", "to", "cc", "bcc", "size", "attachments", "activity"]):
        ch = _stamp(ch)
        if "activity" in ch:  # r6.2 logs both sends and views
            ch = ch[ch["activity"].fillna("Send").str.lower().eq("send")]
        ext = sum(_external_count(ch[c]) for c in ("to", "cc", "bcc") if c in ch)
        rcpt = sum(ch[c].fillna("").map(lambda s: len([a for a in s.split(";") if a]))
                   for c in ("to", "cc", "bcc") if c in ch)
        att = ch["attachments"].fillna("0")
        att = pd.to_numeric(att, errors="coerce").fillna(att.str.count(";") + att.ne("").astype(int)) \
            if att.str.contains(r"[^0-9]").any() else pd.to_numeric(att, errors="coerce").fillna(0)
        g = ch.assign(email=1, email_off=ch["off"], email_ext=ext, email_ext_any=(ext > 0).astype(int),
                      email_rcpt=rcpt, email_att=att,
                      email_kb=pd.to_numeric(ch["size"], errors="coerce").fillna(0) / 1024.0)
        parts.append(g.groupby(["user", "day"])[["email", "email_off", "email_ext", "email_ext_any",
                                                  "email_rcpt", "email_att", "email_kb"]].sum())
    return _sum(parts)


def http_features(root):
    parts = []
    path = os.path.join(root, "http.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    for ch in _read(path, ["date", "user", "url"]):
        ch = _stamp(ch)
        url = ch["url"].fillna("").str.lower()
        cols = {"http": 1, "http_off": ch["off"]}
        for k, kws in URL_GROUPS.items():
            cols[f"http_{k}"] = url.str.contains("|".join(kws), regex=True).astype(int)
        g = ch.assign(**cols)
        parts.append(g.groupby(["user", "day"])[list(cols)].sum())
    return _sum(parts)


def load_answers(answers_root, release):
    """Return the set of (user, day) cells containing at least one malicious
    event, plus a per-insider table (user, scenario, first and last day)."""
    cells = set()
    rows = []
    pattern = os.path.join(answers_root, f"{release}-*", "*.csv")
    for path in glob.glob(pattern):
        scen = os.path.basename(os.path.dirname(path)).split("-")[-1]
        days = []
        with open(path, newline="", encoding="utf-8", errors="ignore") as fh:
            for row in csv.reader(fh):
                if len(row) < 4:
                    continue
                try:
                    d = pd.to_datetime(row[2], format=DATE_FMT).normalize()
                except (ValueError, TypeError):
                    continue
                cells.add((row[3], d))
                days.append(d)
                user = row[3]
        if days:
            rows.append({"user": user, "scenario": int(scen), "start": min(days), "end": max(days),
                         "n_days": len(set(days))})
    return cells, pd.DataFrame(rows)


def build(root, answers_root, release, use_http=True, cache=None):
    if cache and os.path.exists(cache):
        return pd.read_parquet(cache) if cache.endswith(".parquet") else pd.read_pickle(cache)
    blocks = [logon_features(root), device_features(root), file_features(root), email_features(root)]
    if use_http:
        blocks.append(http_features(root))
    df = blocks[0]
    for b in blocks[1:]:
        if len(b):
            df = df.join(b, how="left")
    df = df.fillna(0.0).reset_index()
    df["weekend"] = (df["day"].dt.dayofweek >= 5).astype(int)
    psy = os.path.join(root, "psychometric.csv")
    if os.path.exists(psy):
        p = pd.read_csv(psy).rename(columns={"user_id": "user"})[["user", "O", "C", "E", "A", "N"]]
        df = df.merge(p, on="user", how="left")
    cells, insiders = load_answers(answers_root, release)
    df["label"] = [int((u, d) in cells) for u, d in zip(df["user"], df["day"])]
    df = df.sort_values(["user", "day"]).reset_index(drop=True)
    if cache:
        df.to_pickle(cache)
        insiders.to_csv(os.path.splitext(cache)[0] + "_insiders.csv", index=False)
    return df


STATIC = ["O", "C", "E", "A", "N"]


def add_deviation(df, window=30, min_periods=5, clip=8.0):
    """Per-user behavioural baseline: each count is expressed as a z-score
    against the user's own trailing window (strictly past days)."""
    counts = [c for c in df.columns if c not in ("user", "day", "label", "weekend", *STATIC)]
    g = df.groupby("user", sort=False)[counts]
    mu = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean())
    sd = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).std())
    z = ((df[counts] - mu) / (sd + 1.0)).clip(-clip, clip).fillna(0.0)
    z.columns = [f"z_{c}" for c in counts]
    raw = np.log1p(df[counts].clip(lower=0))
    raw.columns = [f"r_{c}" for c in counts]
    hist = df.groupby("user").cumcount()
    out = pd.concat([df[["user", "day", "label", "weekend"]], raw, z], axis=1)
    out["history"] = hist
    return out
