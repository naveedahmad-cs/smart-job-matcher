# Hybrid vs Keyword Matching Evaluation

## Method

I evaluated both rankers on 120 synthetic candidate-job pairs from
the Week 2 golden-set design: 6 candidates ranked against the same
20 jobs, with 5 jobs in each role family (Backend, Frontend, Data
and AI/ML). This adapts the Week 2 specification, which grouped
12 jobs by 10 candidates, to the direction `rank_jobs` actually
works and keeps Recall@10 meaningful; with only 10 jobs per ranking
it would always be 100 percent. The adaptation also means the label
balance is not the Week 2 target balance, so this is a small
candidate-ranking instantiation of the design, not a claim that
every Week 2 composition target was reproduced.

Labels were assigned before either ranker was run, using the Week 2
rules: required-skill coverage, adjacent-skill substitutes for the
strong-match tier, applied evidence for the ideal tier, a
family-defining core skill for the strong tier so generic Python/SQL
overlap alone stays adjacent, and a seniority gap of two bands or
more forcing label 0. Slice coverage in the frozen file is 20 fresh
and 100 experienced pairs, 20 sparse and 100 detailed pairs, 30
pairs per role family, and counted difficult pairs comprising 18
seniority-gap, 42 wrong-stack and 5 sparse-strong cases. The label counts
are 65 pairs at label 0, 21 at label 1, 28 at label 2 and 6 at
label 3. A result counts as relevant for Precision@5 and Recall@10
when its label is 2 or 3. Metrics are macro-averaged across the six
candidates, so each candidate counts equally even though relevant
job counts vary.

The keyword baseline uses the same normalised required and
nice-to-have skill overlap as the hybrid ranker, renormalised to
[0, 1], but no text similarity. That isolates the one new signal:
the TF-IDF semantic term. The hybrid score is the brief formula,
0.55 required skills + 0.30 nice-to-have skills + 0.15 TF-IDF cosine
similarity, with one vectorizer fitted on the job corpus and reused
for every candidate.

The frozen pairs, including complete candidate and job inputs, are
stored in `data/evaluation/golden_v1.jsonl`.
SHA-256: `e699d79a2e817fadea693a75d7322286dbd5c7c0cbf01748252d244366f5bb07`

Reproduce and verify the numbers with:

```bash
PYTHONPATH=src python -m matching.evaluation
```

The command verifies the frozen file against the coded inputs,
loads candidate/job inputs and labels from that JSONL as the source
of truth, and does not overwrite the golden set.

## Results

| Ranker | Precision@5 | Recall@10 | NDCG@10 (supplementary) |
| --- | ---: | ---: | ---: |
| Keyword-only | 0.767 | 0.944 | 0.930 |
| Hybrid | 0.733 | 0.944 | 0.940 |

Per-candidate results, with relevant jobs defined as label 2 or 3:

| Candidate | Relevant jobs | Keyword P@5 | Hybrid P@5 | Keyword R@10 | Hybrid R@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAND-01 | 9 | 0.800 | 0.800 | 0.667 | 0.667 |
| CAND-02 | 4 | 0.800 | 0.800 | 1.000 | 1.000 |
| CAND-03 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| CAND-04 | 5 | 0.800 | 0.800 | 1.000 | 1.000 |
| CAND-05 | 2 | 0.400 | 0.400 | 1.000 | 1.000 |
| CAND-06 | 5 | 0.800 | 0.600 | 1.000 | 1.000 |

## Interpretation

The hybrid ranker does not beat keyword-only matching on
Precision@5 in this test set, and Recall@10 is tied, because exact
normalised skill overlap already carries most of the signal in
labels that are largely coverage-driven. It does improve graded
ordering quality, with NDCG@10 rising from 0.930 to 0.940, so ideal
and strong jobs tend to sit higher even when the top-five relevant
count does not improve. The single Precision@5 regression is the
sparse fresh-graduate profile, where thin resume text gives TF-IDF
little to work with and generic words can promote a weaker job.

## Limitations and next step

Six candidates is a small evaluation: one top-five change moves
macro Precision@5 by about 0.033, which is exactly the reported
regression. I am reporting the result rather than tuning the set
until hybrid wins. The next step is a larger golden set with more
adjacent-experience cases, such as Flask experience for a FastAPI
role, where semantic similarity should matter most, and only then
reconsidering the text weight.
