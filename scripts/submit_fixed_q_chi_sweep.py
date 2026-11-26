"""Submit one Slurm job for each fixed selection, Q, and chi combination."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ((-0.2, 0.25), (-0.2, 1.0), (-0.001, 0.2))
Q_VALUES = (1, 5, 10, 20)
CHI_VALUES = (0.0, 0.2, 0.4, 0.8, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--save-counts", action="store_true")
    parser.add_argument("--pair-founders", action="store_true")
    parser.add_argument("--batch-size", type=int, default=125)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = {
        "run_fixed_q_chi_case.py": ROOT / "scripts/run_fixed_q_chi_case.py",
        "dl4bi_sps/__init__.py": ROOT / "dl4bi_sps/__init__.py",
        "dl4bi_sps/malaria.py": ROOT / "dl4bi_sps/malaria.py",
        "dl4bi_sps/priors.py": ROOT / "dl4bi_sps/priors.py",
    }
    source_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in sources.items()
    }
    design = dict(
        scenarios=SCENARIOS, Q=Q_VALUES, chi=CHI_VALUES,
        Nh=1000, p_init=0.25, generations=54, replicates=1000,
        seed=args.seed, batch_size=args.batch_size,
        save_counts=args.save_counts, pair_founders=args.pair_founders,
        source_sha256=source_hashes,
    )
    design_path = output / "design.json"
    if design_path.exists():
        if json.loads(design_path.read_text()) != json.loads(json.dumps(design)):
            raise RuntimeError(f"Existing sweep has a different design: {design_path}")
    else:
        design_path.write_text(json.dumps(design, indent=2) + "\n")
    for name, source in sources.items():
        snapshot = output / "source" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists():
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != source_hashes[name]:
                raise RuntimeError(f"Source snapshot changed: {snapshot}")
        else:
            shutil.copy2(source, snapshot)

    receipts_path = output / "submitted_jobs.json"
    receipts = json.loads(receipts_path.read_text()) if receipts_path.exists() else {}
    cases = list(itertools.product(SCENARIOS, Q_VALUES, CHI_VALUES))
    for case_id, ((sw, st), q, chi) in enumerate(cases):
        case_name = f"case_{case_id:02d}_sw{sw:g}_st{st:g}_q{q}_chi{chi:g}"
        if case_name in receipts:
            continue
        case_args = [
            "--output", str(output / case_name),
            "--q", str(q), "--chi", str(chi),
            "--sw", str(sw), "--st", str(st),
            "--nh", "1000", "--p-init", "0.25",
            "--generations", "54", "--replicates", "1000",
            "--batch-size", str(args.batch_size),
            "--seed", str(args.seed), "--case-id", str(case_id),
        ]
        if args.save_counts:
            case_args.append("--save-counts")
        if args.pair_founders:
            case_args.append("--pair-founders")
        command = [
            "sbatch", "--parsable",
            f"--output={output / (case_name + '.%j.out')}",
            f"--error={output / (case_name + '.%j.err')}",
            str(ROOT / "sbatch/fixed_q_chi_case.sh"), str(output), *case_args,
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                check=True, timeout=30)
        job_id = result.stdout.strip()
        if not job_id or not job_id.split(";")[0].isdigit():
            raise RuntimeError(f"Unexpected sbatch receipt: {result.stdout!r}")
        receipts[case_name] = dict(job_id=job_id, case_id=case_id, sw=sw,
                                   st=st, Q=q, chi=chi)
        receipts_path.write_text(json.dumps(receipts, indent=2) + "\n")
        print(f"{len(receipts)}/{len(cases)} submitted: {case_name} job {job_id}", flush=True)


if __name__ == "__main__":
    main()
