# Reproduction experiments

`robustness_v2/` contains the numbered CLAP/MuQ pipeline, frozen target/identity
manifests, and compact 12-dB result baselines. See the
[root README](../README.md) for the run order and required external inputs.

- `pipeline/`: extraction, clean scoring, target selection and attacks.
- `manifests/`: query identity and frozen CLAP targets. The original MuQ target
  CSV still needs to be supplied or rebuilt from its original clean rankings.
- `expected/`: saved overall and initial-rank-bin statistics with source hashes.

Query audio is downloaded separately from Release to `datasets/AI_gen/audios/`. Generated arrays, fitted
models and attack outputs belong in ignored
`datasets/` or `outputs/` directories. Use a separate output root when changing
settings. Retain run configuration, source hashes and environment metadata.
The main paper analysis uses near targets and 12 dB; 6 dB is a control setting.
