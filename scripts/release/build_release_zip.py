"""Build the curated release zip for the EFN-ArcFace code repository.

Whitelist rule (a file is included only if at least one holds):
  * it lives under the importable package (arcefn/);
  * it is a root-level release document/config (README, REPRODUCING,
    CITATION, codemeta, RO-Crate, .zenodo.json, reana.yaml, LICENSE,
    requirements*, Dockerfile/docker-compose, setup.py);
  * it is a script named in REPRODUCING.md, a training/download/cache
    producer, or a figure producer for a paper figure;
  * it is an artifact named in REPRODUCING.md, or a paper-SSOT artifact
    (basename match against the paper repo SSOT, when available), or an
    explicitly listed paper artifact (checkpoints and figure inputs).
Everything else tracked in git (exploratory experiments, probe scripts,
logs) stays in the development repository and is excluded from the release archive.
"""
from __future__ import annotations

import fnmatch
import json
import pathlib
import re
import subprocess
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "dist" / "efn-arcface-release.zip"

ROOT_FILES = {
    "README.md", "REPRODUCING.md", "CITATION.cff", "codemeta.json",
    "ro-crate-metadata.json", "reana.yaml", "LICENSE",
    "requirements.txt",
    "Dockerfile", "docker-compose.yml", "setup.py",
    "ArcEFN_preprint_2026-12-31.pdf",
}
EXCLUDE_BASENAMES = {
    # RF baseline is in REPRODUCING.md's stale map rows but not in the
    # final paper (Table 1 external rows are ParT/ParticleNet/ResNeXt/P-CNN).
    "compute_rf_baseline.py",
    "rf_baseline_results.json",
    # Not used by any included producer and not part of the paper:
    # LorentzNet variant model (no included import), the retired
    # bin-prong-stats producer (figure no longer annotates it), and
    # the docs-gallery angular-collimation figure generator.
    # (cache_jetpt.py IS included: it produces the jet-pt/mass cache
    # that create_ssot.py reads.)
    "lorentznet_arcface.py",
    "compute_bin_prong_stats.py",
    "generate_angular_collimation.py",
}
EXTRA_SCRIPTS = {
    "scripts/analysis/create_ssot.py",
    "scripts/analysis/compute_prototype_distance_evolution.py",
    "scripts/docker_smoke.py",
    "scripts/analysis/compute_causal_sweep.py",
    "scripts/analysis/causal_null_2param.py",
    "scripts/analysis/causal_null_fracmatched.py",
    "scripts/analysis/verify_misc.py",
    "scripts/analysis/compute_seed_replication_physics.py",
    "scripts/analysis/compute_dglap_by_distance.py",
    "scripts/analysis/compute_mass_decorrelation.py",
    "scripts/analysis/compute_mass_decorrelation_operating_points.py",
    "scripts/analysis/compute_herwig_pair_eval.py",
    "scripts/analysis/compute_herwig_tau32_ordering.py",
    "scripts/analysis/compute_herwig_ordering_bins.py",
    "scripts/analysis/compute_gamma_seed_sweep.py",
    "scripts/analysis/compute_margin_scale_geometry.py",
    "scripts/analysis/compute_dim_3way_50k.py",
    "scripts/analysis/compute_dim_seed_sweep.py",
    "scripts/analysis/compute_fullset_geometry.py",
    "scripts/release/build_release_zip.py",
    "scripts/release/traceability.md",
    "scripts/train_arcface.py", "scripts/train_baselines.py",
    "scripts/download_data.py", "scripts/make_cpu_checkpoint.py",
    "scripts/(convert_h5_to_npy.py".replace("(", ""),
    "scripts/provenance/log_run.py",
    "scripts/analysis/compute_test_logits.py",
    "scripts/analysis/cache_physics_features.py",
    "scripts/analysis/cache_jetpt.py",
    "scripts/analysis/compute_bin_figure_stats.py",
    "scripts/analysis/compute_bin_rep_jets.py",
    "scripts/analysis/compute_canonical_pair_reps.py",
    "scripts/analysis/compute_four_extremes.py",
    "scripts/figures/plot_bin_evolution.py",
    "scripts/figures/plot_pca_scatter_3way.py",
    "scripts/figures/plot_dglap_by_distance.py",
    "scripts/figures/compute_canonical_pair.py",
    # Producers of shipped artifacts that REPRODUCING.md's table names in
    # prose only (or as the SSOT gate), added so the archive is runnable:
    "scripts/analysis/verify_ssot.py",
    "scripts/analysis/prototype_distance_evolution_10bin.py",
    "scripts/analysis/compute_tpfp_dglap.py",
    "scripts/analysis/eval_seed_accs.py",
    "scripts/analysis/compute_dimensionality.py",
    "scripts/analysis/compute_ds_metrics_by_bin.py",
    "scripts/analysis/compute_dglap_bin_agreement.py",
    "scripts/analysis/compute_observable_stratified.py",
    "scripts/analysis/compute_ood_kinematics.py",
    "scripts/analysis/compute_coslinear_distance_evolution_10bin.py",
    "scripts/analysis/compute_risk_coverage.py",
    "scripts/analysis/compute_wrong_quadrants.py",
    "scripts/analysis/verify_deferred_analyses.py",
    "scripts/analysis/efn_ce_arcface.py",
    "scripts/analysis/audit_feature_sentinels.py",
    "scripts/analysis/rebuild_derived_caches.py",
    "scripts/figures/compute_distance_dilute.py",
    "scripts/figures/plot_frozen_controls_pca.py",
    "scripts/figures/plot_status_hypersphere_3d.py",
    "scripts/figures/make_combined_figure.py",
}
EXTRA_ARTIFACTS = {
    "experiments/ssot_paper_numbers.json",
    "experiments/physics_sr/norm_summary.json",
    "experiments/RUN_LEDGER.md",
    "experiments/feature_sentinel_audit.json",
    "experiments/seed_replication_physics.json",
    "experiments/dim_seed_sweep.json",
    "experiments/dim_3way_full.json",
    "experiments/dim_seed_sweep_full.json",
    "experiments/mass_window_full.json",
    "experiments/distance_dilute.json",
    "experiments/robustness_s16_m05/checkpoint.pt",
    "experiments/robustness_s16_m05/checkpoint_cpu.pt",
    "experiments/robustness_s16_m05/history.json",
    "experiments/robustness_s16_m05/bin_figure_stats.json",
    "experiments/robustness_s16_m05/canonical_pair_reps.json",
    "experiments/robustness_s16_m05/four_extremes.json",
    "experiments/robustness_s16_m05/herwig_pair_eval.json",
    "experiments/robustness_s16_m05/herwig_tau32_ordering.json",
    "experiments/robustness_s16_m05/herwig_ordering_bins.json",
    "experiments/robustness_s16_m05/frozen_efn_ce_arcface_disjoint.json",
    "experiments/robustness_s16_m05/frozen_part_ordering.json",
    "experiments/robustness_s16_m05/part_arcface_head_train_log.txt",
    "experiments/robustness_s16_m05/margin_scale_geometry.json",
    "experiments/robustness_s16_m05/margin_scale_geometry_full.json",
    "experiments/robustness_s16_m05/multi_seed_geometry_full.json",
    "experiments/robustness_s16_m05/quadrant_scan.json",
    "experiments/robustness_s16_m05/dglap_by_distance.json",
    "experiments/robustness_s16_m05/gamma_seed_sweep.json",
    "experiments/robustness_s16_m05/swap_seed_replication.json",
    "experiments/robustness_s16_m05/dglap_seed_replication.json",
    "experiments/robustness_s16_m05/prototype_distance_evolution_10bin.json",
    "experiments/robustness_s16_m05/table3_extras.json",
    "experiments/baselines_linear_seed_42/checkpoint.pt",
    "experiments/baselines_linear_seed_42/checkpoint_cpu.pt",
    "experiments/baselines_coslinear_seed_42/checkpoint.pt",
    "experiments/baselines_coslinear_seed_42/checkpoint_cpu.pt",
    "experiments/arcface_seed_7/checkpoint.pt",
    "experiments/arcface_seed_7/checkpoint_cpu.pt",
    "experiments/arcface_seed_123/checkpoint.pt",
    "experiments/arcface_seed_123/checkpoint_cpu.pt",
}


def tracked() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise SystemExit(
            "build_release_zip must run inside a git checkout of the code repo "
            "(it archives git-tracked files); an extracted release has no .git"
        ) from exc
    return out.stdout.splitlines()


def repro_refs() -> tuple[set[str], set[str]]:
    """Parse only the markdown table rows of REPRODUCING.md.

    Directory mentions in prose (cache notes, superseded warnings) must
    not blanket-include whole trees, so artifacts are matched exactly
    (with * handled by the caller via fnmatch on the full path).
    """
    scripts: set[str] = set()
    artifacts: set[str] = set()
    for line in (ROOT / "REPRODUCING.md").read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        scripts.update(re.findall(r"([\w./-]+\.py)", line))
        scripts.update(s.rsplit("/", 1)[-1] for s in list(scripts))
        artifacts.update(re.findall(r"(experiments/[\w./*-]+)", line))
    return scripts, artifacts


def ssot_paths() -> set[str]:
    """Full repo-relative artifact paths from the paper SSOT (not basenames:
    basename matching also pulled in same-named files the SSOT never meant,
    e.g. both final_analysis_results.json copies)."""
    paper = ROOT.parent / "ArcEFN-paper" / "experiments_frozen" / "ssot_paper_numbers.json"
    if not paper.exists():
        print(f"WARNING: paper SSOT not found at {paper}; "
              "SSOT-artifact inclusion disabled")
        return set()
    data = json.loads(paper.read_text(encoding="utf-8"))
    entries = data.get("entries", []) if isinstance(data, dict) else data
    paths = set()
    for e in entries:
        if isinstance(e, dict):
            for k in ("artifact", "file", "path"):
                v = e.get(k)
                if isinstance(v, str):
                    paths.add(v)
                    # Paper-repo paths live under experiments_frozen/; the
                    # same artifacts live under experiments/ in this repo.
                    if v.startswith("experiments_frozen/"):
                        paths.add("experiments/" + v[len("experiments_frozen/"):])
    return paths


def main() -> None:
    files = tracked()
    repro_scripts, repro_artifacts = repro_refs()
    ssot_paths_set = ssot_paths()
    include: list[str] = []
    for f in files:
        if pathlib.PurePosixPath(f).name in EXCLUDE_BASENAMES:
            continue
        if f in ROOT_FILES or f.startswith("arcefn/"):
            include.append(f)
        elif f in EXTRA_SCRIPTS or f in repro_scripts or pathlib.PurePosixPath(f).name in repro_scripts:
            include.append(f)
        elif f in EXTRA_ARTIFACTS:
            include.append(f)
        elif f.startswith("experiments/") and f in ssot_paths_set:
            include.append(f)
        elif any(fnmatch.fnmatch(f, a) for a in repro_artifacts):
            include.append(f)
    include = sorted(set(include))
    tracked_set = set(files)
    for label, entries in (("ROOT_FILES", ROOT_FILES),
                           ("EXTRA_SCRIPTS", EXTRA_SCRIPTS),
                           ("EXTRA_ARTIFACTS", EXTRA_ARTIFACTS)):
        for missing in sorted(entries - tracked_set):
            print(f"WARNING: {label} entry not tracked, skipped: {missing}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in include:
            z.write(ROOT / f, f)
    excluded = [f for f in files if f not in set(include)]
    print(f"included {len(include)} files -> {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")
    top = {}
    for f in excluded:
        key = f.split("/")[0]
        top[key] = top.get(key, 0) + 1
    print("excluded by top-level:", top)


if __name__ == "__main__":
    main()
