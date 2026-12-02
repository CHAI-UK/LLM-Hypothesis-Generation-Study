# Where do LLM-generated research ideas land?

This repository contains the code and the result tables behind Figures 2–6 of
the paper. Large language models read a set of real papers from a research
topic (the *focal papers*) and write new research papers (title and abstract).
Every paper, real or generated, is embedded with
[SPECTER2](https://huggingface.co/allenai/specter2), and the generated papers
are compared with held-out real papers from the same topic on three measures:

| measure | question |
|---|---|
| distance to the topic centroid | how far out does a paper sit? |
| distance to the nearest real paper | how far is it from the closest existing work? |
| **ONS** (out-of-span share) | how much of its offset leaves the directions that real papers of the topic span? |

## Contents

- [Experiments and figures](#experiments-and-figures)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start: reproduce the figures](#quick-start-reproduce-the-figures)
- [Running the full pipeline](#running-the-full-pipeline)
- [Corpora](#corpora)
- [Metrics](#metrics)
- [Configuration](#configuration)
- [Reproducibility and deviations recorded as run](#reproducibility-and-deviations-recorded-as-run)

## Experiments and figures

| Figure | Experiment | What varies | Topics | Generators | Generated papers |
|---|---|---|---|---|---|
| 2 | `field_scale` | the generator, across six whole fields | 1,325 (every topic of six OpenAlex fields) | 8 | 50 per topic, from 20 focal papers |
| 3 | `focal_count` | how many focal papers are shown: 5, 10, 20, 50, 100 | 86 (the largest topic of each subfield) | 2 | 50 per topic and focal count |
| 4 | `focal_selection` | which 20 are shown: closest to the topic centroid, random, farthest | 86 | 2 | 50 per topic and arm |
| 5 | `dialogue` | five turns of ideator ↔ judge critique | 86 | 2 | 20 per topic and turn, from 50 focal papers |
| 6 | `personas` | a conservative or radical persona for the ideator or the judge | 86 | 2 | 20 per topic, turn and arm |

The generators are Gemini 3.1 Flash Lite, Gemini 3.8 Flash, GPT-5.4 Nano,
GPT-5.4, Qwen3.5 9B, Qwen3.5 35B-A3B, DeepSeek V4 Flash and DeepSeek V4 Pro
(Figure 2); Figures 3–6 use Gemini 3.1 Flash Lite and GPT-5.4 Nano. In the
dialogue experiments each run is named after its ideator; the other model is
the judge.

Each experiment is one file in `configs/experiments/`, and every experiment
runs the same stages:

```
corpus ─► embed corpus ─► focal sets ─► generate ─► embed generated ─► ONS ─► aggregate ─► figures
```

Tested on Ubuntu 22.04.5 LTS. The attached Docker environment was used for the reported analyses (see also Installation).

## Repository layout

```
run.py                     the command-line entry point (python run.py --help)
configs/
  paths.yaml               where data, results and figures live
  embedding.yaml           SPECTER2 model, exact revisions, text recipe
  models.yaml              LLM providers and generators
  corpora/                 openalex_10k (86 topics), openalex_full (1,325 topics)
  experiments/             one file per experiment
prompts/                   every prompt, as sent to the models
src/                       the pipeline (one module per stage) and src/figures/
results/                   the aggregate tables behind Figures 2-6
docker/Dockerfile          the environment the results were computed in
tests/                     fast checks of the core computations
```

## Installation

**Docker** (the environment the results were computed in):

```bash
docker build -t llm-ideas -f docker/Dockerfile .
docker run --rm -v "$PWD":/workspace -w /workspace llm-ideas python run.py --help
```

**pip** (Python 3.11): install PyTorch 2.7.1 for your platform
(<https://pytorch.org>), then

```bash
pip install -r requirements.txt
```

Typical installation time: approximately 5-10 minutes on a standard desktop computer with a broadband internet connection, excluding installation of Python and platform-specific PyTorch.

**API keys.** Only the `generate` stage calls LLM APIs. Copy `.env.example` to
`.env` and fill in your keys:

```
OPENROUTER_API_KEY=<your-openrouter-api-key>
OPENAI_API_KEY=<your-openai-api-key>
HF_TOKEN=<your-huggingface-token>      # optional
```

`.env` is ignored by git. Never commit it.

Check the installation with `python tests/test_core.py`.

## Quick start: reproduce the figures

The tables in `results/` are enough to draw every figure; no data download and
no GPU are needed:

```bash
python run.py figures all                       # Figures 2-6 -> outputs/figures/
python run.py figures fig3 --pool unweighted    # a figure's per-topic variant
python run.py figures fig2 --no-sig-fill        # options are passed to the figure
```

Expected output: Figures 2–6 are written to `outputs/figures/`. The command also prints the estimated statistics, 95% bootstrap confidence intervals and summary text for each figure.

Typical runtime: about 10-18 seconds on a standard desktop computer.

No non-standard hardware is required to reproduce Figures 2–6 from the supplied result tables. This workflow runs on CPU and does not require a GPU.

## Running the full pipeline

Every stage is one command. `<experiment>` is a name in `configs/experiments/`.

| Stage | Command | Needs |
|---|---|---|
| build the corpus | `python run.py corpus build openalex_10k` | an OpenAlex snapshot ([Corpora](#corpora)) |
| embed the corpus | `python run.py corpus embed openalex_10k` | a GPU (or patience) |
| draw focal sets | `python run.py focal <experiment>` | |
| generate papers | `python run.py generate <experiment>` | API keys; costs money |
| embed generated papers | `python run.py embed <experiment>` | a GPU (or patience) |
| ONS and distances | `python run.py ons <experiment>` | CPU |
| summary tables | `python run.py aggregate <experiment> --to-results` | CPU |
| figures | `python run.py figures <fig2..fig6 \| all>` | CPU |

For example, the focal-count experiment end to end:

```bash
python run.py info focal_count            # what the config resolves to
python run.py corpus build openalex_10k
python run.py corpus embed openalex_10k
python run.py focal focal_count
python run.py generate focal_count --dry-run   # print the prompts; no API call
python run.py generate focal_count
python run.py embed focal_count
python run.py ons focal_count
python run.py aggregate focal_count --to-results
python run.py figures fig3
```

Useful options:

- `--fields`, `--subfields`, `--limit-topics N` (N topics per subfield) restrict
  a stage to part of the corpus, e.g. for a pilot run.
- `--runs` restricts `generate`, `embed` and `ons` to some generators.
- `--data-root DIR` (or `DATA_ROOT`) puts corpora and outputs elsewhere.
- Every stage resumes: finished outputs are kept, and an interrupted
  generation continues where it stopped. `--force` (on `corpus build`,
  `corpus embed`, `focal`, `embed` and `ons`) recomputes instead.

All outputs go under `data_root` (default `data/`):

```
data/corpus/<corpus>/papers/<field>/<subfield>/<topic>.json[l]
data/corpus/<corpus>/embeddings/<field>/<subfield>/<topic>.pkl
data/<experiment>/focal/<field>/<subfield>/<topic>/<focal set>.json
data/<experiment>/runs/<run>/generations/...      generated papers (+ critiques)
data/<experiment>/runs/<run>/embeddings/...
data/<experiment>/ons/pca<N>/...                  per-topic scores, aggregate.csv
```

**Compute.** Generation is bound by the APIs. Embedding is fastest on a GPU.
`ons` is CPU-only: about 40 minutes with 8 CPUs for all 1,325 field-scale
topics and eight generators, minutes for the other experiments.

GPU acceleration is recommended for embedding the full corpus and generated papers but is not required for the figure-reproduction demo. LLM-generation stages require access to the relevant model APIs.

## Corpora

All papers come from [OpenAlex](https://openalex.org). The corpora were built
from the OpenAlex works snapshot of **2026-06-26**. Download the snapshot as
described at <https://docs.openalex.org/download-all-data/openalex-snapshot>,
for example in Parquet form:

```bash
aws s3 sync s3://openalex/data/parquet/works works-snapshot --no-sign-request
```

`corpus build` reads the snapshot split by primary topic
(`data/topic_id=<T>/*.parquet`, plus `manifest.json` and `topics.json`; see
`src/corpus_build.py`). Point `openalex_snapshot` in `configs/paths.yaml` at
it. OpenAlex updates its snapshot, so a newer snapshot gives slightly different
papers. With the 2026-06-26 snapshot and DuckDB 1.5.4 (whose hash function
orders the papers; pinned in `requirements.txt`),
`configs/corpora/openalex_10k.yaml` (the topic ids and the recorded sampling
seed of every topic) recreates the 86-topic corpus paper for paper.

The 1,325-topic corpus of `field_scale` holds every paper of every topic of
six fields. This repository does not build it; `configs/corpora/openalex_full.yaml`
describes the file format the pipeline expects.

## Metrics

**Held-out real papers.** Per topic, the real papers are split into three
disjoint sets: the focal papers (every focal set of the experiment), 1,000
*held-out* papers, and 200 *PCA* papers (both drawn with fixed seeds). The
generated papers are compared with the held-out papers on every measure.

**ONS, untruncated PCA.** A PCA of the 200 PCA papers keeps every direction
they span (199; fewer if some are exact duplicates). For a paper *x*, with
*m* the PCA papers' mean,

    ONS(x) = ‖(x − m) outside the spanned directions‖² / ‖x − m‖²

Neither the generated nor the held-out papers helped fit the PCA, so both
sides of the comparison are out of sample. One draw per topic serves every
cell (focal count, arm, turn) and generator, so they are all compared against
the same held-out papers through the same directions. `--pca-n` (or `ons.pca_n`
in the experiment config) changes the PCA size.

**Distances.** Euclidean, to the mean of all the topic's papers and to the
topic's nearest paper (for a held-out paper, its own row and exact copies are
skipped).

**Per-topic contrasts** (`results/<experiment>/pca200/aggregate.csv`):
`cles` = P(generated > held-out), ties counted ½ (0.5 = no difference);
`ratio` = median(generated) / median(held-out); `z` = (median(generated) −
mean(held-out)) / sd(held-out).

**Pooling in the figures.** A cell is the median over topics, balanced across
domains (Figures 3–6) or across subfields within a domain (Figure 2), with a
percentile-bootstrap 95% CI (2,000 resamples, topics resampled within a group,
groups never resampled). `--pool unweighted` pools the topics directly.

## Configuration

- **Paths:** `configs/paths.yaml`, or a git-ignored `configs/paths.local.yaml`,
  or the environment variables `DATA_ROOT`, `HF_HOME`, `OPENALEX_SNAPSHOT`,
  `RESULTS_DIR`, `FIGURES_DIR`.
- **Models:** `configs/models.yaml` lists each generator's model id; each
  experiment's `runs` say which provider (`openrouter` or `openai`) a run used.
  To add a generator, add it to `models.yaml` and to an experiment's `runs`.
- **Prompts:** `prompts/batch/` (single-shot generation) and
  `prompts/dialogue/` (ideator and judge, neutral / conservative / radical).
  `python run.py generate <experiment> --dry-run` prints the exact prompts.
- **Embedding:** `configs/embedding.yaml` pins the SPECTER2 base model and
  adapter revisions; text is `title.lower() + [SEP] + abstract.lower()`,
  truncated to 288 tokens, [CLS] vector.

## Reproducibility and deviations recorded as run

**What reproduces exactly.** From `results/`, the figures and their printed
estimates. From the generated papers and the corpora, every ONS value,
distance and table: the tables in `results/` were recomputed with this code
from the original embeddings and match the original analysis. Re-embedding
gives float differences of about 1e-5 (GPU vs CPU), and ONS differs from run to
run only in the last digits of a float64.

**What does not.** LLM generations: the APIs take no seed and model versions
behind an id can change, so a new run gives new papers whose measures agree
statistically, not exactly. The generated papers are not part of this
repository.

The configs record how the published runs were actually made, including:

1. **Gemini 3.1 Flash Lite, `field_scale`, Chemistry:** its 101 Chemistry
   topics were generated with an earlier system prompt (`prompts/batch/expert.json`)
   instead of `prompts/batch/ambitious.json`, which every other field and
   generator used (`prompt_overrides` in `configs/experiments/field_scale.yaml`).
2. **Temperature.** Requests through the `openai` provider send no temperature,
   because these models accept only the default (1.0): GPT-5.4 in `field_scale`,
   and GPT-5.4 Nano in `focal_count`, `focal_selection`, `dialogue` and
   `personas` (as ideator or judge). All other requests use 0.8 (generation)
   or 0.3 (judge). GPT-5.4 Nano in `field_scale` went through OpenRouter at 0.8.
3. **Short cells.** Where API batches failed, a few cells have fewer
   generated papers than requested (one cell in `dialogue`, five in
   `personas`); the figures list them and use the papers present.
4. **Small topics and duplicates.** Five `field_scale` topics are too small for
   1,000 held-out papers next to the 200 PCA papers; they keep what remains
   (`holdout_short`). OpenAlex holds some exact-duplicate papers: a held-out
   paper identical to a PCA paper is dropped (`holdout_dup_of_pca`), and a PCA
   set with duplicates spans fewer directions (`pca_n_components`). Every
   row of the result tables carries these flags.

## License

This code is released under the Apache License 2.0. See `LICENSE` for details.

## Citation

```bibtex
@misc{liu2026largelanguagemodelsextend,
      title={Large Language Models Extend Known Research But Do Not Create New Research Directions},
      author={Zhihua Liu and Kurt Butler and Damian Machlanski and Danilo Bueno and Sotirios A. Tsaftaris},
      year={2026},
      eprint={2610.17439},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2610.17439},
}
