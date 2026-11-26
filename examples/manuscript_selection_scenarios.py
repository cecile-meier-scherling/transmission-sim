"""Run four illustrative selection scenarios with matched founding populations."""
import csv
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from dl4bi_sps.malaria import MalariaTransmission, _simulate_jitted
from dl4bi_sps.priors import Prior


def main():
    out = Path('outputs/manuscript_selection_scenarios') / os.environ.get('SLURM_JOB_ID', 'local')
    out.mkdir(parents=True, exist_ok=False)
    settings = [('neutral', 0., 0.), ('within_host_cost', -.1, 0.),
                ('transmission_advantage', 0., .3), ('competing_selection', -.1, .3)]
    reps, generations, nh, q, chi, p_init, seed = 100, 120, 1000, 5, .5, .05, 20261115
    sim = MalariaTransmission(num_hosts=Prior('fixed', {'value': nh}))
    founder_key, simulation_key = random.split(random.key(seed))
    initial = sim.initial_state(founder_key, reps, q, p_init)
    state = replace(initial,
        chi=jnp.full((4 * reps,), chi),
        sw=jnp.repeat(jnp.array([s[1] for s in settings]), reps),
        st=jnp.repeat(jnp.array([s[2] for s in settings]), reps),
        p_init=jnp.tile(initial.p_init, 4),
        num_hosts=jnp.tile(initial.num_hosts, 4),
        num_hosts_by_state=jnp.tile(initial.num_hosts_by_state, (4, 1)))
    counts, mutants, alleles, _ = _simulate_jitted(simulation_key, state, generations)
    counts, mutants, alleles = map(np.asarray, (counts, mutants, alleles))
    assert counts.shape[:2] == (400, 120)
    np.testing.assert_array_equal(counts.sum(-1), nh)
    for i in range(1, 4):
        np.testing.assert_array_equal(counts[:reps, 0], counts[i*reps:(i+1)*reps, 0])
    mixed = counts[:, :, (mutants > 0) & (mutants < alleles)].sum(-1) / nh
    prevalence = counts[:, :, mutants > 0].sum(-1) / nh
    # Distinguish pooled allele frequency from mean within-host allele frequency.
    pooled = (counts * mutants).sum(-1) / (counts * alleles).sum(-1)
    mean_host = (counts * (mutants / alleles)).sum(-1) / nh
    np.savez_compressed(out / 'trajectories.npz', host_counts=counts,
        state_num_mutants=mutants, state_num_alleles=alleles,
        pooled_mutant_frequency=pooled, mean_host_mutant_frequency=mean_host,
        mixed_infection_fraction=mixed, mutant_host_prevalence=prevalence)
    with (out / 'trajectories.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['scenario', 'sw', 'st', 'replicate', 'generation',
                         'pooled_mutant_frequency', 'mean_host_mutant_frequency',
                         'mixed_infection_fraction', 'mutant_host_prevalence'])
        for i, (name, sw, st) in enumerate(settings):
            for rep in range(reps):
                index = i * reps + rep
                for g in range(generations):
                    writer.writerow([name, sw, st, rep, g, pooled[index, g],
                                     mean_host[index, g], mixed[index, g], prevalence[index, g]])
    metadata = dict(settings=settings, replicates_per_setting=reps, num_generations=generations,
        Nh=nh, Q=q, chi=chi, p_init=p_init, seed=seed,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        jax_version=jax.__version__, devices=[str(d) for d in jax.devices()],
        notes='Illustrative, not fitted Uganda estimates. Generation 0 is founding population; '
              'all stored generations precede within-host selection. Founders matched across settings; '
              'no trajectories filtered.')
    (out / 'design.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (out / 'simulation_script.py').write_text(Path(__file__).read_text())
    print(f'Completed 400 trajectories x 120 stored generations: {out}', flush=True)


if __name__ == '__main__':
    main()
