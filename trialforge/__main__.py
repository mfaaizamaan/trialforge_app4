"""Command line: python -m trialforge <command>."""
from __future__ import annotations

import argparse
import subprocess
import sys
import warnings
from pathlib import Path

from . import config, datasets


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="trialforge", description="Agentic target-trial emulation preparation (research tool).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("datasets", help="list datasets and whether they are on disk")
    g = sub.add_parser("generate", help="generate the fixed-seed synthetic datasets")
    g.add_argument("--seed", type=int, default=config.SEED)
    sub.add_parser("fetch-eunomia", help="download the public OHDSI Eunomia GiBleed sample (one request to GitHub)")
    r = sub.add_parser("run", help="run the whole workflow headless and write the study package")
    r.add_argument("--dataset", default="eunomia_gibleed", choices=sorted(datasets.REGISTRY))
    r.add_argument("--time-zero", choices=["first_initiation", "diagnosis_date"], default=None,
                   help="override the protocol's time-zero rule (diagnosis_date is the deliberately flawed design)")
    r.add_argument("--seed", type=int, default=config.SEED)
    r.add_argument("--approve-as", default="cli-user", help="name recorded as approving the protocol")
    r.add_argument("--out", default=None, help="output folder (default outputs/<dataset>)")
    sub.add_parser("lab", help="run the scenario acceptance suite")
    sub.add_parser("app", help="start the Streamlit app")
    a = ap.parse_args(argv)

    if a.cmd == "datasets":
        for d in datasets.REGISTRY.values():
            print(f"{d.id:18} {'on disk' if datasets.is_available(d) else 'not generated':14} {d.name}")
        return 0
    if a.cmd == "generate":
        from .synth import generate_to_disk
        for d in datasets.REGISTRY.values():
            if d.kind == "synthetic":
                log = generate_to_disk(d.scenario, datasets.dataset_dir(d), seed=a.seed)
                print(f"{d.id}: {log['row_counts']['person']} people -> {datasets.dataset_dir(d)}")
        return 0
    if a.cmd == "fetch-eunomia":
        print("downloaded to", datasets.fetch_eunomia())
        return 0
    if a.cmd == "run":
        from .orchestrator import Study
        st = Study(a.dataset, seed=a.seed, allow_download=True)
        p = st.draft_protocol()
        if a.time_zero:
            st.set_protocol(p.model_copy(update={"time_zero": p.time_zero.model_copy(update={"rule": a.time_zero})}))
        st.approve(a.approve_as)
        st.run_mapping()
        if st.mapping.verdict == "BLOCKED":
            print("Feasibility: BLOCKED")
            for b in st.mapping.blockers:
                print("  -", b)
            return 2
        st.build_cohort(); st.run_design_checks(); st.run_analysis()
        out = Path(a.out) if a.out else config.OUTPUT_DIR / a.dataset
        paths = st.export(out)
        print(st.mode_label)
        print(f"Feasibility: {st.mapping.verdict} {st.mapping.counts()}")
        print("Cohort:", st.cohort.arm_n())
        for c in st.all_checks():
            print(f"  [{c.status.upper():4}] {c.title}")
        print("\n" + st.headline + "\n")
        print("Wrote", len(paths), "files to", out)
        return 0
    if a.cmd == "lab":
        from .lab import run_suite
        res = run_suite()
        bad = 0
        for c in res:
            print(("SKIP " if c.skipped else "PASS " if c.passed else "FAIL ") + f"{c.case} [{c.dataset}]")
            for e in c.expectations:
                print(f"     {'ok ' if e.passed else 'XX '} {e.name}: {e.detail}")
            bad += 0 if (c.passed or c.skipped) else 1
        print(f"\n{sum(1 for c in res if c.passed)}/{len(res)} cases passed")
        return 1 if bad else 0
    if a.cmd == "app":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(config.ROOT / "app.py")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
