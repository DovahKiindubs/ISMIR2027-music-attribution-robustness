# Structure-aware Music Attribution Robustness

Targeted FIR attacks against music attribution using **CLAP / MuQ × prototype /
diagonal GMM / full GMM**. The experiments use 100 generated tracks and 1,043
structural segments; the main analysis uses scorer-local near targets and 12 dB.

```text
src/                  encoders, reference fitting, scoring, attacks and analysis
scripts/              data preparation, figure generation and environment checks
experiments/          numbered launchers, frozen manifests and result baselines
configs/              paper settings
requirements/, docker/  dependencies and environments
tests/                CPU regression tests
datasets/AI_gen/audios/  query MP3s downloaded from Release (ignored by Git)
datasets/metadata/    manifests, frozen structures, reference metadata and prompts
embedding/            pinned CLAP/MuQ submodules
outputs/              generated results and caches (ignored by Git)
```

## Install

Use Python 3.10, Git, `ffmpeg` and `libsndfile`. Run commands from the repository
root. The following Torch installation targets Linux/NVIDIA CUDA 12.1:

```bash
git submodule update --init --recursive
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python scripts/reproduce/prepare_metadata.py --restore
```

For CPU tests, install the appropriate Torch 2.5.1 build and
`python -m pip install -e '.[dev]'`. Check the installation with
`python -m unittest discover -s tests -v` and
`python scripts/reproduce/smoke_cli.py`; neither downloads pretrained weights.

## Data

Frozen query segmentation and [generation prompts](datasets/metadata/suno_prompts.md)
are included. Query audio is distributed separately as `AI_gen_audio.zip` with
`AI_gen_audio.zip.sha256` in GitHub Releases. Download both files to the repository
root, then verify and extract (on Linux, use `sha256sum -c` instead of `shasum`):

```bash
shasum -a 256 -c AI_gen_audio.zip.sha256
unzip AI_gen_audio.zip -d datasets
```

This creates `datasets/AI_gen/audios/001_v01.mp3`, etc. The archive contains the
100 original MP3s without transcoding. The metadata restore command places the
manifest and structure JSON under `datasets/AI_gen/`. Artist/title information
stays in metadata, not filenames.
See [metadata fields and file mapping](datasets/metadata/README.md).

Provide the original Last.fm reference audio/structures or complete fitted caches,
and obtain CLAP `630k-audioset-best.pt` and MuQ `OpenMuQ/MuQ-large-msd-iter` weights.
CLAP loads its checkpoint through the pinned local implementation; use
`MUQ_REVISION` to pin the MuQ snapshot or `MUQ_MODEL` for an identical local snapshot.
Default reference model directories are:

```text
datasets/last_fm/{mean_prototype,gmm_diag_prototype,gmm_full_prototype}/
outputs/robustness_v2/lastfm_muq_structure_embeddings/{mean_prototype,gmm_diag,gmm_full}/
```

Each cache needs its index, artist CSVs and model arrays; GMM caches also need
`pca.npz`. Metadata alone is not a fitted cache. To build caches from reference
inputs, use `python -m music_attribution.reference.<module> --help` with modules
`clap`, `extract_muq`, `build_prototypes` and `fit_gmms`, or the launchers in
`scripts/reference/`. Keep the existing fitting defaults. All-In-One uses its
separate Docker environment.

Original reference data/caches and weights are not included, and no complete
corpus download URL or historical environment lock is configured. Exact historical
results require those original artifacts. Record new runtime versions with
`python scripts/reproduce/record_environment.py --output outputs/environment.json`.

## Run

Use foreground execution so each stage finishes before the next. CLAP targets
are already frozen; MuQ targets are generated independently from MuQ rankings.

```bash
export RUNTIME=native BACKGROUND=0 GPU_DEVICE=0
bash experiments/robustness_v2/pipeline/01_extract_query_embeddings.sh
bash experiments/robustness_v2/pipeline/02_score_clean.sh
bash experiments/robustness_v2/pipeline/06_extract_muq_query_embeddings.sh
bash experiments/robustness_v2/pipeline/07_score_muq_clean.sh
bash experiments/robustness_v2/pipeline/08_generate_muq_targets.sh

set -a
source configs/paper.env
set +a
bash experiments/robustness_v2/pipeline/05_run_e03_all.sh
bash experiments/robustness_v2/pipeline/10_run_e06_muq_all.sh
```

The original MuQ target CSV is not included: stage 08 requires the matching MuQ
clean outputs. Each encoder must have 1,043 ordered segments and zero skipped
clean predictions. CLAP query cache defaults to `datasets/AI_gen/embeddings`,
MuQ to `outputs/robustness_v2/embeddings/muq_ai_gen`.

The preset uses 17 taps, 48 kHz, 1,500 steps, four restarts and 12 dB; set
`BUDGETS_DB="6 12"` to include the control. Attacks use native Python; select a GPU
with `CUDA_VISIBLE_DEVICES` or `DEVICE`. Use separate cache/output paths for smoke
tests or changed settings. Flat filenames changed metadata hashes, so rebuild
query/clean outputs and do not resume reports made with the former paths.

## Results

```bash
music-attribution-summarize \
  --attack-root outputs/robustness_v2/attacks/E03_budgeted_scorer_local \
  --output-dir outputs/robustness_v2/analysis/clap
music-attribution-summarize \
  --attack-root outputs/robustness_v2/attacks/E06_muq_replication \
  --output-dir outputs/robustness_v2/analysis/muq
python scripts/analysis/generate_e03_selected_frequency_response_pdf.py
```

Summaries include overall and initial-rank-bin tables. Success means final target
rank 1; distortion medians use successes only, while skipped attacks remain in
the overall denominator. Compare with `experiments/robustness_v2/expected/`.
The FIR figure also needs the per-segment reports and kernels. Historical source
hashes in the baselines identify the original result files.
