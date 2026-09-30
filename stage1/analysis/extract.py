"""Build a tidy per-(model, arm, prompt, seed, task) table from paper 1's scored caches.

Reads the read-only paper-1 checkout (xmloakland/actreg) and writes
stage1/data/p1_cells.csv plus a provenance manifest. Generations are dropped; only the
scored fields the Stage-1 power analysis needs are kept.
"""
import csv, hashlib, json, os, re, subprocess, sys

ACTREG = os.environ.get("ACTREG_DIR", "/home/user/actreg")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")

# Paper-1 arm codes -> Stage-1 names. Reproduction (F2_*) and confirmatory (EX_*) use
# different suffixes for the same arms.
ARMS = {"A0": "base", "A1": "prompt_only", "A2": "steering", "A3": "actreg", "A3v2": "actreg",
        "A3v1": "bb_corpus", "A4": "task_only", "A4v2": "task_only", "A5": "sham", "A5v2": "sham",
        "BoN4": "bon4"}
PROMPTS = {"neutral": "neutral", "cohesion": "directive", "directive": "directive"}
FIELDS = ["source", "model", "arm", "prompt", "seed", "task", "difficulty",
          "parses", "pass", "mean_red", "joint"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rows_from(path, source, model, arm, prompt, seed):
    for r in json.load(open(path)):
        passed = r.get("test_pass", r.get("pass"))
        yield {"source": source, "model": model, "arm": ARMS[arm], "prompt": PROMPTS[prompt],
               "seed": seed, "task": r["id"], "difficulty": r.get("difficulty", ""),
               "parses": int(bool(r.get("parses"))), "pass": int(bool(passed)),
               "mean_red": "" if r.get("mean_red") is None else float(r["mean_red"]),
               "joint": int(bool(r.get("joint")))}


def collect():
    files = []
    rep = os.path.join(ACTREG, "code", "reproduction", "cache")
    pat = re.compile(r"^F2_(A\w+?)_(neutral|cohesion)(?:_s(\d+))?\.json$")
    for f in sorted(os.listdir(rep)):
        m = pat.match(f)
        if m:
            files.append((os.path.join(rep, f), "repro8", "qwen3b", m[1], m[2],
                          "NA" if m[3] is None else m[3]))
    conf = os.path.join(ACTREG, "code", "confirmatory", "results")
    pat = re.compile(r"^EX_(A\d)_(neutral|directive)_s(\w+)\.json$")
    for model in sorted(os.listdir(conf)):
        cdir = os.path.join(conf, model, "cache")
        for f in sorted(os.listdir(cdir)):
            m = pat.match(f)
            if m:
                files.append((os.path.join(cdir, f), "confirm3", model, m[1], m[2], m[3]))
    return files


def extract_gate_sweep():
    """Per-run pass rates from paper 1's gate-rate dose-response sweep (deduplicated)."""
    src = os.path.join(ACTREG, "code", "confirmatory", "diagnostics", "gate_sweep",
                       "results.jsonl")
    seen = {}
    for line in open(src):
        r = json.loads(line)
        if r["kind"] != "eval":
            continue
        key = (r["model"], r["arm"], str(r["target"]), r["seed"])
        if key in seen and seen[key]["pass_rate"] != r["pass_rate"]:
            raise ValueError(f"conflicting re-emission for {key}")
        seen[key] = r
    with open(os.path.join(OUT, "gate_sweep_runs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "arm", "target", "gate_mean", "seed", "pass"])
        for (model, arm, target, seed), r in sorted(seen.items(), key=lambda kv: str(kv[0])):
            w.writerow([model, ARMS[arm], target, r.get("gate_mean"), seed, r["pass_rate"]])
    return src, len(seen)


def main():
    os.makedirs(OUT, exist_ok=True)
    gs_src, gs_n = extract_gate_sweep()
    files = collect()
    n = 0
    with open(os.path.join(OUT, "p1_cells.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for path, *key in files:
            for row in rows_from(path, *key):
                w.writerow(row); n += 1
    commit = subprocess.run(["git", "-C", ACTREG, "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    files.append((gs_src,))
    manifest = {"actreg_commit": commit, "n_rows": n, "gate_sweep_runs": gs_n,
                "files": {os.path.relpath(p, ACTREG): sha(p) for p, *_ in files}}
    json.dump(manifest, open(os.path.join(OUT, "p1_cells.manifest.json"), "w"), indent=1)
    print(f"{n} rows + {gs_n} gate-sweep runs from {len(files)} files @ {commit[:7]}")


if __name__ == "__main__":
    sys.exit(main())
