"""Plot frequency trajectories and annual log-odds selection for the fixed-Q/chi sweep."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/transmission-fixed-q-chi-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_controlled_q_log_odds import first_endpoint, fit_prefix


DEFAULT_INPUT = ROOT / "outputs/fixed_q_chi_54gen_20261124"
DEFAULT_OUTPUT = ROOT / "manuscript_figs/main"

# Five high-contrast colors from the color-vision-deficiency-safe Okabe–Ito
# palette. The order is fixed so each chi value has the same color in every
# trajectory, point estimate, and legend entry.
OKABE_ITO = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")


def load_case(path: Path, replicates: int, generations: int, batch_size: int) -> np.ndarray:
    blocks = []
    ids = []
    for start in range(0, replicates, batch_size):
        with np.load(path / f"batch_{start:04d}.npz") as saved:
            blocks.append(saved["mean_host_frequency"])
            ids.append(saved["replicate"])
    np.testing.assert_array_equal(np.concatenate(ids), np.arange(replicates))
    frequencies = np.concatenate(blocks, axis=0).astype(np.float64)
    if frequencies.shape != (replicates, generations):
        raise ValueError(f"Unexpected trajectory shape in {path}: {frequencies.shape}")
    if not np.isfinite(frequencies).all() or ((frequencies < 0) | (frequencies > 1)).any():
        raise ValueError(f"Invalid allele frequencies in {path}")
    return frequencies


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_selection_table(design: dict, slopes: dict, scenario: tuple,
                         output: Path) -> None:
    """Export the plotted coefficients at full precision and as a readable table."""
    sw, st = scenario
    qs, chis = design["Q"], design["chi"]
    rows = []
    cells = []
    for chi in chis:
        values = [f"{chi:g}"]
        for index, q in enumerate(qs):
            summary = slopes[(sw, st, q, chi)]
            rows.append(dict(panel=chr(ord("E") + index), Nh=design["Nh"],
                             p_init=design["p_init"], generations_per_year=6,
                             **summary))
            values.append(f"{summary['mean_annual_slope']:.4f} ± "
                          f"{summary['sd_annual_slope']:.4f}")
        cells.append(values)
    stem = "fixed_q_chi_selection_coefficients"
    save_csv(output / f"{stem}.csv", rows)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axis("off")
    headers = [r"$\chi$"] + [rf"$Q={q:g}$ (panel {chr(ord('E') + i)})"
                               for i, q in enumerate(qs)]
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center",
                     colWidths=[.10] + [.225] * len(qs), bbox=[0, .15, 1, .75])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("0.85")
        cell.set_linewidth(.6)
        cell.set_facecolor("0.91" if row == 0 else ("0.97" if row % 2 == 0 else "white"))
        if row == 0:
            cell.get_text().set_weight("bold")
    fig.suptitle("Annual log-odds slopes (mean ± SD)", fontsize=14, y=.97)
    fig.text(.5, .86,
             rf"$N_h={design['Nh']:,},\ p_{{init}}={design['p_init']:g},\ "
             rf"s_w={sw:g},\ s_t={st:g}$", ha="center", fontsize=11)
    fig.text(.5, .055,
             f"{design['replicates']:,} replicates per combination; six generations per year.\n"
             "Each replicate: OLS of log odds against generation before first loss or fixation; "
             "slope × 6.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.035, right=.985, top=.83, bottom=.17)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=260)
    plt.close(fig)


def make_figure(design: dict, curves: dict, slopes: dict, scenarios: list,
                output: Path, stem: str) -> None:
    qs = design["Q"]
    chis = design["chi"]
    if len(chis) > len(OKABE_ITO):
        raise ValueError(f"The figure supports at most {len(OKABE_ITO)} chi colors")
    colors = OKABE_ITO[:len(chis)]
    # Match the typography used by the LAGER supplemental validation figure.
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(
        2 * len(scenarios), len(qs), figsize=(16, 5.7 * len(scenarios)),
        gridspec_kw={"height_ratios": [1, 1] * len(scenarios)},
        layout="constrained", squeeze=False,
    )
    for scenario_index, (sw, st) in enumerate(scenarios):
        scenario_slopes = [
            slopes[(sw, st, q, chi)] for q in qs for chi in chis
        ]
        low = min(0, *(row["mean_annual_slope"] - row["sd_annual_slope"]
                       for row in scenario_slopes))
        high = max(0, *(row["mean_annual_slope"] + row["sd_annual_slope"]
                        for row in scenario_slopes))
        padding = 0.06 * (high - low or 1)
        for q_index, q in enumerate(qs):
            upper = axes[2 * scenario_index, q_index]
            lower = axes[2 * scenario_index + 1, q_index]
            annual_means = []
            annual_sds = []
            for chi, color in zip(chis, colors):
                key = (sw, st, q, chi)
                mean, p10, p90 = curves[key]
                generation = np.arange(len(mean))
                upper.fill_between(generation, p10, p90, color=color, alpha=0.17, lw=0)
                upper.plot(generation, mean, color=color, lw=1.7,
                           label=rf"$\chi={chi:g}$")
                annual_means.append(slopes[key]["mean_annual_slope"])
                annual_sds.append(slopes[key]["sd_annual_slope"])
            for chi, color, mean, sd in zip(chis, colors, annual_means, annual_sds):
                lower.errorbar(chi, mean, yerr=sd, color=color, fmt="o", ms=5,
                               capsize=2.5, lw=1.2, zorder=2)
            upper.axhline(design["p_init"], color="0.55", ls=":", lw=0.8)
            lower.axhline(0, color="0.5", ls=":", lw=0.8)
            upper.set(xlim=(0, design["generations"] - 1), ylim=(-0.025, 1.025))
            upper.set_title(rf"$Q={q:g}$", fontsize=10, fontweight="normal", pad=6)
            upper.set_xticks([0, 10, 20, 30, 40, 53])
            upper.set_xlabel("Generation")
            lower.set(xlim=(-0.05, 1.05), xticks=chis,
                      ylim=(low - padding, high + padding))
            lower.set_xlabel(r"Superinfection probability ($\chi$)")
            if q_index == 0:
                upper.set_ylabel("Mean within-host\nmutant frequency")
                lower.set_ylabel("Annual log-odds slope\n(mean $\\pm$ 1 SD)")
            upper.grid(axis="y", alpha=0.2)
            lower.grid(axis="y", alpha=0.2)
            upper.spines[["top", "right"]].set_visible(False)
            lower.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(chis),
               frameon=False, fontsize=8, handlelength=1.8)
    fig.suptitle("Transmission structure and annual selection", fontsize=12)
    for index, ax in enumerate(axes.flat):
        lower_row = (index // len(qs)) % 2 == 1
        label_x = -0.22 if index % len(qs) == 0 else -0.08
        ax.text(label_x, 1.0 if lower_row else 1.04,
                 chr(ord("A") + index), fontsize=10, fontweight="bold",
                 ha="left", va="bottom",
                 transform=ax.transAxes, clip_on=False)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=260)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    analysis_output = source / "figures"
    analysis_output.mkdir(parents=True, exist_ok=True)
    design = json.loads((source / "design.json").read_text())
    receipts = json.loads((source / "submitted_jobs.json").read_text())
    all_scenarios = [tuple(x) for x in design["scenarios"]]
    scenarios = all_scenarios[:1]
    if len(receipts) != len(all_scenarios) * len(design["Q"]) * len(design["chi"]):
        raise ValueError("The submitted job count does not match the design")

    curves = {}
    slopes = {}
    curve_rows = []
    slope_rows = []
    for name, receipt in sorted(receipts.items(), key=lambda item: item[1]["case_id"]):
        sw, st, q, chi = (receipt[k] for k in ("sw", "st", "Q", "chi"))
        if (sw, st) not in scenarios:
            continue
        key = (sw, st, q, chi)
        complete = json.loads((source / name / "complete.json").read_text())
        if complete["slurm_job_id"] != receipt["job_id"]:
            raise ValueError(f"Completion record does not match job receipt: {name}")
        f = load_case(source / name, design["replicates"],
                      design["generations"], design["batch_size"])
        mean = f.mean(axis=0)
        p10, p90 = np.quantile(f, [0.1, 0.9], axis=0)
        curves[key] = (mean, p10, p90)
        for generation, (m, lo, hi) in enumerate(zip(mean, p10, p90)):
            curve_rows.append(dict(sw=sw, st=st, Q=q, chi=chi,
                                   generation=generation, n=design["replicates"],
                                   mean_frequency=float(m), p10=float(lo), p90=float(hi)))

        first = first_endpoint(f)
        end = np.minimum(first - 1, design["generations"] - 1)
        fit = fit_prefix(f, end)
        annual = 6 * fit["slope"]
        valid = annual[np.isfinite(annual)]
        if not len(valid):
            raise ValueError(f"No estimable selection slopes for {name}")
        summary = dict(sw=sw, st=st, Q=q, chi=chi,
                       n_replicates=design["replicates"], n_estimable=len(valid),
                       n_endpoint_before_final=int(np.sum(first < design["generations"])),
                       mean_annual_slope=float(valid.mean()),
                       sd_annual_slope=float(valid.std(ddof=1)) if len(valid) > 1 else float("nan"),
                       median_annual_slope=float(np.median(valid)))
        slopes[key] = summary
        slope_rows.append(summary)

    save_csv(analysis_output / "frequency_timecourses.csv", curve_rows)
    save_csv(analysis_output / "annual_log_odds_slopes.csv", slope_rows)
    make_figure(design, curves, slopes, scenarios, output, "fixed_q_chi_trajectories_and_selection")
    make_selection_table(design, slopes, scenarios[0], output)
    if output != analysis_output:
        for extension in ("png", "pdf"):
            shutil.copy2(output / f"fixed_q_chi_trajectories_and_selection.{extension}",
                         analysis_output / f"fixed_q_chi_trajectories_and_selection.{extension}")
    methods = dict(
        frequency="Arithmetic mean of within-host mutant frequency across Nh hosts, computed for each replicate; curves show mean and pointwise 10th–90th replicate percentiles. All 1,000 replicates are included, including those at 0 or 1.",
        annual_selection="For each replicate, fit logit(frequency) against generation by OLS over the initial contiguous interval before its first exact 0 or 1. Multiply the fitted per-generation slope by 6 generations/year; plotted points are means with one sample SD of estimable replicate slopes. No clipping or pseudocounts.",
        endpoint="A slope requires at least two interior frequency observations; n_estimable is reported in annual_log_odds_slopes.csv. Pre-endpoint fits may span different durations, so this is a descriptive apparent selection rate.",
        pairing="Founding populations are paired across parameter combinations with the same Q; transmission random streams are independent across cases.",
        plotted_scenarios=scenarios,
        panel_labels="A–D: frequency trajectories; E–H: annual selection slopes.",
        source=str(source),
    )
    (analysis_output / "methods.json").write_text(json.dumps(methods, indent=2) + "\n")
    (analysis_output / "plot_script.py").write_text(Path(__file__).read_text())
    print(f"Plotted {len(slopes)} cases; estimable slope counts: "
          f"{min(x['n_estimable'] for x in slope_rows)}–"
          f"{max(x['n_estimable'] for x in slope_rows)} of {design['replicates']}")
    print(output)


if __name__ == "__main__":
    main()
