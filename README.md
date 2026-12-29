# Early depression detection from Reddit histories

We study how early a classifier can identify users with self-reported depression labels in [eRisk 2025 Task 2](https://erisk.irlab.org/2025/index.html). After cleaning, the dataset contains **343,153 posts by 891 users**, including 102 labelled positive.

For offline research only. Do not use these models for diagnosis or screening. Keep posts, user IDs, labels, predictions and annotations private.

## Pipeline

1. The [preprocessing notebook](data-processing.ipynb) cleans posts, retrieves parent text for replies and sorts each user's history chronologically.
2. The pipeline extracts [per-post features](script/post_features.py) and updates [history statistics](script/features_history.py) using only posts seen so far.
3. A [causal Transformer](script/seq_model.py) scores each user after every post. An [alarm](script/seq_eval.py) fires after `k` consecutive scores at or above a threshold.
4. We repeat [stratified five-fold cross-validation](script/cv_splits.py) three times, splitting by user with seed 2025. In each outer training set, we select the threshold and `k` that maximise latency-weighted F1 on out-of-fold predictions.

## Experiments

| Experiment | What is compared |
|---|---|
| Individual features | PHQ-9 similarity, LIWC word categories, language style matching (LSM), reply–parent cosine similarity and posting behaviour against a text-free baseline |
| Combinations and ablations | LIWC and LSM added to PHQ, plus separate tests of function words, pronouns, and content and emotion words |
| Reference systems | Frozen and adapter-tuned MentalRoBERTa, TF-IDF logistic regression and a rule that flags the first post matching a self-report pattern |
| Early detection | ROC-AUC after a fixed number of posts, recall, false alarm rate, median delay among true positives and latency-weighted F1 |
| Pre-disclosure evaluation | Full histories versus histories truncated just before the first match in both classes. Users without a match keep their full history. |
| Error analysis | Overlap in missed users and false alarms, history length, mental health vocabulary and manual review |

## Reproduce the paper without training

Run commands from the repository root. The scripts generate assets for [paper/acl_latex.tex](paper/acl_latex.tex) and leave `paper_long/` unchanged.

**Compile the paper** with Tectonic using the existing tables and figures. The first build may download TeX packages, including `enumitem`.

```bash
(cd paper && tectonic -X compile --untrusted acl_latex.tex)
```

**Rebuild Tables 2–11 and Figures 1–3** on CPU from saved summaries using Python 3.12. This overwrites generated assets in `paper/`. If your copy lacks any of the following inputs, the [full run](#running) generates them.

- `models/v2/cv_all/{summary,pairs}.csv`
- `docs/figures/{groups_*,lsm_ablation*,error_rule_baseline}.csv`
- CSV files and `metadata.json` in `Results/v2/pre_disclosure/` and `Results/v2/additional_significance/`

```bash
python -m pip install numpy==2.3.3 pandas==2.3.3 matplotlib==3.10.7
python script/paper/make_tables.py
python script/paper/make_figures.py
```

Recompile after regeneration. Table 1 and the numerical results in the prose are written directly in LaTeX. Recomputing statistical tests requires held-out predictions.

## Setup

The full run uses Python 3.12 and one BF16-capable CUDA GPU for adapter training. For CPU checks, skip the CUDA-specific PyTorch command.

```bash
conda create -n erisk python=3.12 -y
conda activate erisk
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

These checks use synthetic data or preview an experiment without training on study data.

```bash
python tests/test_pipeline.py
python tests/test_cv.py
python tests/test_pre_disclosure.py
python script/shuffled_parent.py plan
```

## Running

### 1. Prepare the inputs

Obtain the collection from the eRisk organisers under their data-use agreement. [Paths](script/paths.py) are relative to the repository root.

| Input | Default location | Override |
|---|---|---|
| Thread JSON files | `Data/all_combined/*.json` | `ERISK_THREADS_DIR` |
| User ID and 0/1 label, whitespace-separated, no header | `Data/shuffled_ground_truth_labels.txt` | `ERISK_LABELS_FILE` |

- Supply the licensed LIWC files `script/liwc.py` and `script/liwc_script.py` separately.
- Initialise the PHQ scorer with `git submodule update --init --recursive` in a Git checkout. Archives need `extremism/item-scoring/` and `extremism/data/scales/PHQ-9_archetype_scale.txt`.
- Cache or allow downloads of `distilgpt2`, `all-MiniLM-L6-v2`, `mixedbread-ai/mxbai-embed-large-v1` and `mental/mental-roberta-base`.

```bash
python -m pip install jupyter==1.1.1 ipykernel==7.1.0
python -m nltk.downloader -d nltk_data punkt_tab
jupyter lab data-processing.ipynb
```

Run all cells in order using the same environment. The notebook writes `Results/v2/{train,test}.csv` and `Features/v2/{train,test}_features.pkl`. Feature assembly needs the relative entropy step even though cross-validation excludes this label-dependent feature.

### 2. Train the models

Cross-validation pools both tables and splits by user. Complete all 15 adapter jobs first. `cv_all.py` skips adapter folds with missing inputs. Use fresh caches if the data, row order, features or model versions change.

```bash
(
  set -e
  for split in train test; do
    python script/embed_posts.py "$split" --device cuda:0
  done
  for repeat in 0 1 2; do
    for fold in 0 1 2 3 4; do
      python script/cv_ft.py --repeat "$repeat" --outer "$fold" --device cuda:0
    done
  done
  python script/cv_all.py --repeats 3 --device cuda:0
  python script/cv_tfidf.py --repeats 3
  python script/cv_all.py --repeats 3 --device cuda:0 --configs \
    context_only only_SIM only_LSM only_OWN_LIWC only_BEHAVIOR only_LSMX_no_par
  python script/cv_all.py --repeats 3 --device cuda:0 --configs \
    only_LSM_function only_LSMX_function only_LSM_pronoun only_LSM_content
)
```

Each configuration should have 15 prediction files under `models/v2/cv_all/<config>/`. See [feature_cols.py](script/feature_cols.py) for the full configuration list.

### 3. Analyse predictions

These CPU analyses reuse the cleaned tables, features, adapter scores and predictions. Pre-disclosure evaluation keeps the models and alarm rules fixed. Paired tests use 2,000 stratified user bootstrap samples with Holm correction by metric and comparison family.

```bash
python script/cv_significance.py --repeats 3 --boot 2000
python script/feature_group_analysis.py
python script/error_analysis.py
python script/error_analysis.py lean2_without_RE
python script/lsm_ablation.py
python script/pre_disclosure.py --repeats 3 --boot 2000 --seed 0
python script/additional_significance.py --repeats 3 --boot 2000
```

Check the summaries before [regenerating the paper assets](#reproduce-the-paper-without-training).

| Output | Expected result |
|---|---|
| `models/v2/cv_all/{summary,pairs}.csv` | 15 configurations with three repeats each and 22 comparisons |
| `docs/figures/lsm_ablation_pairs.csv` | Seven comparisons involving four LSM subsets |
| `Results/v2/additional_significance/pairs.csv` | Five exploratory comparisons, corrected separately |
| `Results/v2/pre_disclosure/timing.csv` | For `ft_logit`, the original pattern and label 1, the reported run flagged 41 of 83 users before the match in at least two repeats |

The first matching phrase is a textual reference point. It cannot establish when symptoms began or when a user first disclosed them.

Manual review requires private annotation sheets. [annotation_material.py](script/annotation_material.py) reads the initial case list and [fn_analysis.py](script/fn_analysis.py) uses the completed annotations.

## Optional experiments

**Single split.** Reproducing the earlier runs requires the original `splits/user_split.csv`. Without it, preprocessing creates a new assignment with seed 42.

```bash
python script/run_experiments.py only_PHQ lean lean2 all --seeds 42 43 44 --device cuda:0
```

**Extensions.** These two experiments require new model fits and are outside the reported results.

```bash
# Add matching features directly to PHQ and compare with the saved PHQ baseline.
python script/cv_all.py --repeats 3 --device cuda:0 --configs \
  lean_PHQ_plus_LSM lean_PHQ_plus_LSMX_no_par
python script/lsm_cv_summary.py --boot 2000

# Compare real reply–parent pairs with random, length and topic controls.
# The audit and training steps use the LIWC counts in Results/v2/liwc/.
python script/shuffled_parent.py audit --shard 0 15
python script/shuffled_parent.py train --device cuda:0
python script/shuffled_parent.py summarize
```

Results go to `Results/v2/lsm_cv_ablation/` and `Results/v2/shuffled_parent/seed_2026/`, respectively.
