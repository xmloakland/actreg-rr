"""Render the five pre-registered hypotheses of the main study as a LaTeX table body.

Reads <root>/actreg_rr/runs/RESULTS.json (read-only; written by harness/actreg2/analysis.py)
and writes <root>/actreg_rr/paper/manuscript/sections/gen/hypotheses.tex (CRLF, like the
other generated bodies). Every number in the body is rounded from the JSON here; nothing
is typed by hand except the hypothesis statements, which paraphrase the docstring of
analysis.py (F1 = small edit, F2 = LoRA, probe@sel = ActReg at gate rate 0.19,
probe@sat = ActReg at gate rate 0.93, task-only = plain, anchor = protection).
"""
import json
import sys

SRC = r"<root>\actreg_rr\runs\RESULTS.json"
DST = r"<root>\actreg_rr\paper\manuscript\sections\gen\hypotheses.tex"

STATEMENTS = {
    "H1": r"LoRA with the alignment term minus plain LoRA $>0$, neutral pass ($n=60$)",
    "H2": (r"Pooled over the small edit and LoRA: (regularized at gate rate 0.19 minus "
           r"regularized at 0.93) minus (sham at 0.19 minus sham at 0.93) $>0$, neutral "
           r"pass ($n=120$)"),
    "H3": r"Plain LoRA minus the directive prompt alone $>0$, directive joint-win ($n=60$)",
    "H4": (r"$|$protection of LoRA minus protection of the small edit$|<0.20$, neutral "
           r"pass, paired by seed (TOST; $n=60$)"),
    "H5": (r"$|$plain LoRA minus plain small edit$|<0.10$, directive joint-win (TOST; "
           r"$n=60$)"),
}


def fmt_p(p: float) -> str:
    if p < 1e-3:
        m, e = ("%.1e" % p).split("e")
        return "$%s{\\times}10^{%d}$" % (m, int(e))
    return "%.3f" % p


def fmt_level(x: float) -> str:
    s = "%.4f" % x
    return s.rstrip("0").rstrip(".")


def status(h: str, rec: dict) -> str:
    s = rec["status"]
    if s.startswith("not applicable"):
        return "not applicable (no collapse in LoRA)"
    if h == "H5" and rec.get("difference"):
        return "not supported; difference %s" % rec["difference"]
    return s


def main() -> int:
    d = json.load(open(SRC, encoding="utf-8"))
    H = d["hypotheses"]
    rows = []
    for h in ("H1", "H2", "H3", "H4", "H5"):
        r = H[h]
        n = int(r["n"])
        assert ("$n=%d$" % n) in STATEMENTS[h], (h, n)
        lo, hi = r["ci95"]
        est = "$%+.2f$ [$%+.2f$, $%+.2f$]" % (r["mean"], lo, hi)
        rows.append("%s & %s & %s & %s & %s & %s \\\\" % (
            h, STATEMENTS[h], est, fmt_p(r["p"]), fmt_level(r["holm_threshold"]),
            status(h, r)))
    rows.append("\\bottomrule")
    body = "\r\n".join(rows) + "\r\n"
    with open(DST, "wb") as f:
        f.write(body.encode("ascii"))
    sys.stdout.write(body.replace("\r\n", "\n"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
