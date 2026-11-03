"""Write the LaTeX bodies of supplement Tables S19-S23 (the configuration studies) from the
report JSONs in runs_factors, one file per table (s19.tex ... s23.tex) in the directory given
as the only argument; the bodies were pasted into supplement.tex unchanged. CPU only.

Usage (from paper/manuscript): python gen_round3_tables.py <out_dir>
"""
import json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs_factors") + os.sep
K = json.load(open(R + "k_report.json"))
S6 = json.load(open(R + "s6_report.json"))
S7 = json.load(open(R + "s7_report.json"))
SEC = K["secondary"]
NAME = {"qwen3b": "Qwen-3B", "sc2_3b": "StarCoder2-3B", "granite3b": "Granite-3B",
        "qwen7b": "Qwen-7B", "qwen1p5b": "Qwen-1.5B"}
def f(x): return "--" if x is None else "%.3f" % x
def lrtex(lr):
    m = {3e-6: r"$3\times10^{-6}$", 1e-5: r"$10^{-5}$", 3e-5: r"$3\times10^{-5}$", 1e-4: r"$10^{-4}$",
         2e-4: r"$2\times10^{-4}$", 2.5e-4: r"$2.5\times10^{-4}$", 3e-4: r"$3\times10^{-4}$",
         5e-4: r"$5\times10^{-4}$", 1e-3: r"$10^{-3}$", 2e-3: r"$2\times10^{-3}$"}
    for k, v in m.items():
        if abs(k - lr) < 1e-12: return v
    raise ValueError(lr)
out = []
# S19: dense lr grid
LRS = [3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3]
s19 = []
for m, fam in [("qwen3b", "F1"), ("sc2_3b", "F1"), ("granite3b", "F1"), ("qwen7b", "F1"), ("qwen3b", "F2"), ("sc2_3b", "F2")]:
    app = "small edit" if fam == "F1" else "LoRA"
    cells = []
    for lr in LRS:
        key = "s4.%s.%s.lr%s" % (m, fam, repr(lr) if lr < 1e-4 else ("%g" % lr))
        cells.append(SEC.get(key))
    rows = [("neutral pass", "neutral_pass"), ("directive joint-win", "joint"),
            ("pass, no refactor", "pass_norefac"), ("refactor, copies excl.", "copyex")]
    for i, (lab, k) in enumerate(rows):
        first = "%s, %s" % (NAME[m], app) if i == 0 else ""
        s19.append(" & ".join([first, lab] + [f(c[k]) if c else "--" for c in cells]) + r" \\")
    s19.append(" & ".join(["", "seeds"] + [str(len(c["seeds"])) if c else "--" for c in cells]) + r" \\")
    s19.append(r"\midrule")
s19 = s19[:-1]
out.append(("s19", s19))
# S20: diag
s20 = []
for m in ("qwen3b", "sc2_3b"):
    p = K["k2"]["per_model"][m]
    for i, lr in enumerate([2.5e-4, 5e-4, 1e-3, 2e-3]):
        cells = []
        for st in (100, 200, 400, 800):
            key = "%g@%d" % (lr, st)
            cells.append("%.3f (%.2f)" % (p["neutral_t_pass"][key], p["edit_norm"][key]))
        s20.append(" & ".join([NAME[m] if i == 0 else "", lrtex(lr)] + cells) + r" \\")
    s20.append(r"\midrule")
s20 = s20[:-1]
out.append(("s20", s20))
# S21: s5 and fullft at V-selected lr
LEV = [("ref", "small edit, probe layer, batch 1 (reference)"), ("bs4", "batch 4"), ("bs8", "batch 8"),
       ("F1@probe-3", "small edit, probe layer $-3$"), ("F1@probe+3", "small edit, probe layer $+3$"),
       ("F1@last", "small edit, last layer"), ("F2@all", "LoRA, all layers"),
       ("F2@probe", "LoRA, probe layer only"), ("F2@last", "LoRA, last layer only"),
       ("layer@probe", "full fine-tuning of the probe layer"), ("layer@last", "full fine-tuning of the last layer")]
k4 = K["k4"]["per_level"]
s21 = []
base = {"qwen3b": (S7["qwen3b"]["base_t_neutral_pass"], S7["qwen3b"]["base_t_directive_joint"]),
        "sc2_3b": (S7["sc2_3b"]["base_t_neutral_pass"], S7["sc2_3b"]["base_t_directive_joint"])}
SELMD = {}
for line in open(R + "k_report.md", encoding="utf-8"):
    if line.startswith("| s5.") or line.startswith("| fullft."):
        parts = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(parts) == 10:
            SELMD[parts[0]] = parts
for m in ("qwen3b", "sc2_3b"):
    s21.append(" & ".join([NAME[m], "base model", "--", "--", "--", f(base[m][0]), f(base[m][1])] + ["--"] * 5) + r" \\")
    for lev, lab in LEV:
        sname = "s5.%s.%s" % (m, lev)
        p = SELMD[sname]
        safe = "no" if k4[sname]["lowest_safe_lr"] is None else "yes"
        lr = float(p[1]); seeds = len(json.loads(p[2]))
        # columns: joint, pass&no-refac, fail&refac, fail&no-refac, copyex, strict, neutral
        j, pnr, fr, fnr, ce, st, nu = p[3:10]
        s21.append(" & ".join(["", lab, lrtex(lr), str(seeds), safe, nu, j, pnr, fr, fnr, ce, st]) + r" \\")
    s21.append(r"\midrule")
kk = K["k8"]
s21.append(" & ".join(["Qwen-1.5B", "base model", "--", "--", "--", f(kk["base_t_neutral_pass"]), "--"] + ["--"] * 5) + r" \\")
for lev, lab in [("full", "full fine-tuning, all weights"), ("F1", "small edit, layer 19"), ("F2", "LoRA, all layers")]:
    sname = "fullft.qwen1p5b.%s" % lev
    p = SELMD[sname]
    safe = "yes" if kk["selected"][lev]["safe"] else "no"
    lr = float(p[1]); seeds = len(json.loads(p[2]))
    j, pnr, fr, fnr, ce, st, nu = p[3:10]
    s21.append(" & ".join(["", lab, lrtex(lr), str(seeds), safe, nu, j, pnr, fr, fnr, ce, st]) + r" \\")
out.append(("s21", s21))
# S22: s6 curves (seeds 700-701)
s22 = []
for meas, mlab in (("directive_joint", "directive joint-win"), ("neutral_pass", "neutral pass")):
    s22.append(r"\multicolumn{7}{l}{\emph{%s}} \\" % ("$T$ " + mlab))
    cq = S6["selected"]["per_model"]["qwen3b"]["curves"][meas]
    cs = S6["selected"]["per_model"]["sc2_3b"]["curves"][meas]
    for k in ("base", 1, 3, 5, 10, 15, "all"):
        row = []
        for c in (cq, cs):
            if k in ("base", "all"):
                row += [f(c[k]), "", ""]
            else:
                row += [f(c.get("top%d" % k)), f(c.get("last%d" % k)), f(c.get("random%d" % k))]
        lab = {"base": "0 (base)", "all": "all"}.get(k, str(k))
        s22.append(" & ".join([lab] + row) + r" \\")
    if meas == "directive_joint": s22.append(r"\midrule")
out.append(("s22", s22))
# S23: s7 per layer
s23 = []
rq = {r["layer"]: r for r in S7["qwen3b"]["rows"]}
rs = {r["layer"]: r for r in S7["sc2_3b"]["rows"]}
for L in range(36):
    a = rq[L]; row = [str(L), "%.3f" % a["auc"], f(a["t_neutral_pass"]), f(a["t_directive_joint"])]
    if L in rs:
        b = rs[L]; row += ["%.3f" % b["auc"], f(b["t_neutral_pass"]), f(b["t_directive_joint"])]
    else:
        row += ["", "", ""]
    s23.append(" & ".join(row) + r" \\")
out.append(("s23", s23))
for name, rows in out:
    open(sys.argv[1] + "/" + name + ".tex", "w", newline="\n").write("\n".join(rows) + "\n")
    print("==", name); print("\n".join(rows))
