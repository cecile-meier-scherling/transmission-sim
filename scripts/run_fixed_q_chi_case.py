"""Run one fixed-parameter malaria case in resumable replicate batches."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import numpy as np

from dl4bi_sps.malaria import MalariaTransmission
from dl4bi_sps.priors import Prior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q", type=int, required=True)
    parser.add_argument("--chi", type=float, required=True)
    parser.add_argument("--sw", type=float, required=True)
    parser.add_argument("--st", type=float, required=True)
    parser.add_argument("--nh", type=int, required=True)
    parser.add_argument("--p-init", type=float, required=True)
    parser.add_argument("--generations", type=int, required=True)
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--case-id", type=int, required=True)
    parser.add_argument("--save-counts", action="store_true")
    parser.add_argument("--pair-founders", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.q >= 1 and args.nh >= 2 and args.generations >= 1 and args.replicates >= 1 and args.batch_size >= 1):
        parser.error("Q, Nh, generations, replicates, and batch size must be positive")
    if not (0 <= args.chi <= 1 and -1 < args.sw <= 0 and 0 <= args.st <= 1 and 0 <= args.p_init <= 1):
        parser.error("One or more probability or selection parameters are out of range")
    if not args.allow_cpu and not all(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("A GPU is required for this job")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    params = dict(Q=args.q, chi=args.chi, sw=args.sw, st=args.st,
                  Nh=args.nh, p_init=args.p_init, generations=args.generations,
                  replicates=args.replicates, batch_size=args.batch_size,
                  seed=args.seed, case_id=args.case_id,
                  save_counts=args.save_counts, pair_founders=args.pair_founders)
    manifest = output / "parameters.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != params:
            raise RuntimeError(f"Existing output has different parameters: {manifest}")
    else:
        manifest.write_text(json.dumps(params, indent=2) + "\n")

    sim = MalariaTransmission(**{
        name: Prior("fixed", {"value": value}) for name, value in
        (("num_hosts", args.nh), ("chi", args.chi), ("sw", args.sw), ("st", args.st))
    })
    for start in range(0, args.replicates, args.batch_size):
        n = min(args.batch_size, args.replicates - start)
        path = output / f"batch_{start:04d}.npz"
        if path.exists():
            with np.load(path) as previous:
                np.testing.assert_array_equal(previous["replicate"], np.arange(start, start + n))
                assert previous["mean_host_frequency"].shape == (n, args.generations)
                if args.save_counts:
                    assert previous["host_counts"].shape == (n, args.generations, 3 * args.q + 2)
            continue

        # Shared founding keys match founders within each Q when requested.
        founder_case = args.q if args.pair_founders else args.case_id
        founder_key = jax.random.fold_in(
            jax.random.fold_in(jax.random.key(args.seed), founder_case), start
        )
        transition_key = jax.random.fold_in(
            jax.random.fold_in(jax.random.key(args.seed + 1), args.case_id), start
        )
        initial = sim.initial_state(founder_key, n, args.q, args.p_init)
        from dl4bi_sps.malaria import _simulate_jitted
        counts, mutants, alleles, _ = _simulate_jitted(
            transition_key, initial, args.generations
        )
        counts, mutants, alleles = map(np.asarray, (counts, mutants, alleles))
        if counts.shape != (n, args.generations, 3 * args.q + 2):
            raise RuntimeError(f"Unexpected counts shape: {counts.shape}")
        if not np.all(counts.sum(axis=-1) == args.nh):
            raise RuntimeError("Host population size was not conserved")
        state_freq = mutants.astype(np.float64) / alleles
        mean_host = np.einsum("bgs,s->bg", counts.astype(np.float64), state_freq) / args.nh
        pooled = np.einsum("bgs,s->bg", counts.astype(np.float64), mutants.astype(np.float64))
        pooled /= np.einsum("bgs,s->bg", counts.astype(np.float64), alleles.astype(np.float64))
        if not np.isfinite(mean_host).all() or not ((mean_host >= 0) & (mean_host <= 1)).all():
            raise RuntimeError("Invalid allele frequency")
        payload = dict(mean_host_frequency=mean_host.astype(np.float32),
                       pooled_frequency=pooled.astype(np.float32),
                       replicate=np.arange(start, start + n, dtype=np.int32))
        if args.save_counts:
            payload.update(host_counts=counts.astype(np.uint16),
                           state_num_mutants=mutants, state_num_alleles=alleles)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **payload)
        temporary.replace(path)
        print(f"{start + n}/{args.replicates} replicates complete", flush=True)

    complete = dict(**params, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                    jax_version=jax.__version__, devices=[str(d) for d in jax.devices()])
    (output / "complete.json").write_text(json.dumps(complete, indent=2) + "\n")


if __name__ == "__main__":
    main()
