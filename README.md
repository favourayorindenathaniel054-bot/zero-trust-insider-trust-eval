# Does accumulated trust improve insider threat response in Zero Trust networks?

Code for the manuscript *"Does Accumulated Trust Improve Insider Threat Response in Zero Trust Networks? A Friction-Budgeted Evaluation of Continuous Trust Algorithms"* by Md Tarake Siddique, Md. Tauhid Hossain Rubel and Shekh Tareq Ali.

The repository implements:

- user-day behavioural feature extraction for the CMU CERT insider threat datasets, with per-user deviation baselines (`ctrust/features.py`);
- three unsupervised encoders: Isolation Forest, a dense autoencoder and a GRU behaviour forecaster (`ctrust/models.py`);
- the CTRA family of accumulated-trust algorithms (Beta trust with forgetting, tolerance and asymmetry; EWMA as a special case) and the friction-budgeted allow / step-up / deny policy (`ctrust/trust.py`);
- the three experiments reported in the paper.

Everything runs on a CPU. On a four-core laptop with 3.8 GB of RAM, a full run on CERT r4.2 takes about 36 minutes.

## Data

The CMU CERT Insider Threat Test Dataset (Lindauer, 2020) is at https://doi.org/10.1184/R1/12841247. Download `r4.2.tar.bz2` and `answers.tar.bz2` and extract them, for example to `data/r4.2` and `data/answers`. The free-text `content` columns of `http.csv`, `email.csv` and `file.csv` are never read, so you can drop them during extraction to save about 11 GB of disk.

## Reproduce

```bash
pip install -r requirements.txt

# Experiment 1: stateless vs accumulated trust, ablations, sensitivity (Tables 2-3, Figure 3)
python run_experiments.py --root data/r4.2 --answers data/answers --release r4.2 --out results_r4.2 --seeds 5

# Experiment 2: hybrid policy selected on pre-test data only, plus a random-score baseline (Table 2)
python run_v2.py --cache results_r4.2/features_r4.2.pkl --out results_v2 --seeds 5

# Experiment 3: matched-friction sweep and per-scenario coverage (Table 4, Figures 2 and 4)
python run_tradeoff.py --cache results_r4.2/features_r4.2.pkl --out results_tradeoff --seeds 5
```

The tables reported in the paper are in [`results/`](results/).

## Smoke test

```bash
python tests/make_toy_cert.py toy
python run_experiments.py --root toy/r4.2 --answers toy/answers --out toyout --seeds 1
```

The toy data only checks that the pipeline runs end to end. No reported result comes from it.

## Protocol in brief

- Strictly temporal split: 30-day warm-up, then 35% training, 10% calibration and 55% test.
- Encoders are fitted on the training window without labels.
- Step-up and deny thresholds are quantiles of calibration-window risk. The defaults let 2% of user-days be challenged and 0.2% denied.
- Insider coverage is the share of test-window insiders challenged or denied between their first malicious day and 7 days after their last.
- Every configuration runs with 5 seeds.

## Licence

MIT. See `LICENSE`.
