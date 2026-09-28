"""Check the workstation before spending GPU time.  `python -m actreg2.preflight`

Verifies: vendored asset hashes, the 67-check bench gate, the oracle floor, the pinned
library versions, the GPU and its memory, that each model's weights can be found, and
prints the queue's remaining work. Exits non-zero on any hard failure.
"""
from __future__ import annotations

import importlib
import json
import sys

from . import config as K

PINNED = {"torch": "2.6.0", "transformers": "5.5.4"}


def main(argv=None) -> int:
    ok = True

    def report(name, good, detail=""):
        nonlocal ok
        ok = ok and good
        print("[%s] %-28s %s" % ("ok" if good else "FAIL", name, detail), flush=True)

    from . import bench
    try:
        bench.verify_assets()
        report("asset hashes", True, "PROVENANCE.json")
    except SystemExit as e:
        report("asset hashes", False, str(e))
    g = bench.run_gate()
    report("bench v3 self-check", g["passed"], "%d/%d checks" % (g["n_ok"] + g["shape_ok"], g["n_checks"]))
    floor = bench.oracle_floor(bench.load_tasks())
    report("oracle floor", all(floor.values()), "%d/%d tasks pass their own test"
           % (sum(floor.values()), len(floor)))
    for mod, want in PINNED.items():
        try:
            v = importlib.import_module(mod).__version__
            report("%s version" % mod, v.split("+")[0] == want, "%s (pinned %s)" % (v, want))
        except ImportError:
            report("%s version" % mod, False, "not installed")
    try:
        import torch
        cuda = torch.cuda.is_available()
        report("CUDA", cuda, torch.cuda.get_device_name(0) if cuda else "no GPU visible")
        if cuda:
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            report("GPU memory", gb >= 20, "%.1f GB" % gb)
    except ImportError:
        pass
    try:
        from huggingface_hub import try_to_load_from_cache
        for m, spec in K.MODELS.items():
            hit = try_to_load_from_cache(spec["hf"], "config.json")
            print("[%s] %-28s %s" % ("ok" if isinstance(hit, str) else "warn", "weights: " + m,
                                     "in local HF cache" if isinstance(hit, str) else
                                     "not cached (downloads on first use)"), flush=True)
    except Exception as e:  # pragma: no cover
        report("HF cache", False, str(e))
    from . import design as D
    from . import run as R
    fz = D.load_frozen(required=False)
    print("[info] frozen design: %s" % ("present" if fz else "absent (run the pilot, then freeze)"))
    if fz:
        print(json.dumps(R.status(fz), indent=1))
    else:
        for it in ("sd", "f2feas"):
            print("[info] pilot %-7s %s" % (it, D.estimate(D.pilot_jobs(it))))
    print("\nPREFLIGHT %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
