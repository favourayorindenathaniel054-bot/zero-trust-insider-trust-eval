"""Writes a tiny dataset in the CERT r4.2 file layout. It exists only to
smoke-test the pipeline end to end; no reported result comes from it."""
import csv
import os
import sys
from datetime import datetime, timedelta

import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(1)
os.makedirs(os.path.join(out, "r4.2"), exist_ok=True)
os.makedirs(os.path.join(out, "answers", "r4.2-1"), exist_ok=True)
users = [f"U{i:04d}" for i in range(60)]
insiders = {"U0003": 120, "U0017": 150, "U0042": 170}
start = datetime(2010, 1, 4)
F = lambda t: t.strftime("%m/%d/%Y %H:%M:%S")
files = {k: open(os.path.join(out, "r4.2", f"{k}.csv"), "w", newline="") for k in ["logon", "device", "file", "email", "http"]}
W = {k: csv.writer(v) for k, v in files.items()}
W["logon"].writerow(["id", "date", "user", "pc", "activity"])
W["device"].writerow(["id", "date", "user", "pc", "activity"])
W["file"].writerow(["id", "date", "user", "pc", "filename", "content"])
W["email"].writerow(["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"])
W["http"].writerow(["id", "date", "user", "pc", "url", "content"])
ans = {u: open(os.path.join(out, "answers", "r4.2-1", f"r4.2-1-{u}.csv"), "w", newline="") for u in insiders}
n = 0
for d in range(200):
    day = start + timedelta(days=d)
    if day.weekday() >= 5:
        continue
    for u in users:
        mal = u in insiders and insiders[u] <= d < insiders[u] + 6
        t = day + timedelta(hours=8 + rng.normal(0, 0.5))
        rows = [("logon", [F(t), u, "PC-1", "Logon"])]
        for _ in range(rng.poisson(5)):
            rows.append(("http", [F(t + timedelta(hours=rng.uniform(0, 8))), u, "PC-1", "http://news.com/a", "x"]))
        for _ in range(rng.poisson(3)):
            rows.append(("email", [F(t + timedelta(hours=rng.uniform(0, 8))), u, "PC-1", "a@dtaa.com", "", "", f"{u}@dtaa.com", "20000", "0", "x"]))
        if mal:
            tt = day + timedelta(hours=22)
            mrows = [("logon", [F(tt), u, "PC-9", "Logon"]), ("device", [F(tt), u, "PC-9", "Connect"])]
            mrows += [("file", [F(tt), u, "PC-9", f"secret{k}.zip", "x"]) for k in range(8)]
            mrows += [("http", [F(tt), u, "PC-9", "http://wikileaks.org/upload", "x"])]
            for k, r in mrows:
                n += 1
                W[k].writerow([f"{{M{n}}}"] + r)
                csv.writer(ans[u]).writerow([k, f"{{M{n}}}"] + r)
        rows.append(("logon", [F(t + timedelta(hours=9)), u, "PC-1", "Logoff"]))
        for k, r in rows:
            n += 1
            W[k].writerow([f"{{X{n}}}"] + r)
for f in list(files.values()) + list(ans.values()):
    f.close()
with open(os.path.join(out, "r4.2", "psychometric.csv"), "w") as fh:
    fh.write("employee_name,user_id,O,C,E,A,N\n")
    for u in users:
        fh.write(f"x,{u},{rng.integers(10,50)},{rng.integers(10,50)},{rng.integers(10,50)},{rng.integers(10,50)},{rng.integers(10,50)}\n")
print("toy dataset written to", out)
