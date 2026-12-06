# Results summary (generated from the CSVs in results/)

Run date: 2026-12-06 14:14
LLM generation: UNVERIFIED on this run (Ollama not running)
Dense embeddings: UNVERIFIED on this run: Ollama embeddings were not available, so 'dense' was not evaluated and hybrid used LSA instead.
Real PDF: 1 file(s), 69 pages

## End-to-end tests

Source: `results/e2e_tests.csv`

| test | status |
| --- | --- |
| E1 generation: answer comes from the generator (mode = llm) and contains the key fact | PASS |
| E2 citations: real citation validated; fabricated id [MADE-UP-99] flagged | PASS |
| E3 abstention: unanswerable question -> 'not found', generator never called | PASS |
| E4 filtering: public sees no obsolete/staff chunks; staff role can see STAFF-15 | PASS |
| E5 fallback: LLM error -> extractive answer with a valid citation (mode = fallback) | PASS |
| E6 live Ollama | SKIPPED |

## Experiment 1: retrieval methods (tuning set)

Source: `results/exp1_benchmark_summary.csv`

| method | n | hit1 | hit3 | hit5 | mrr | hit3_lo | hit3_hi | ms_per_query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | 32 | 0.719 | 0.812 | 0.875 | 0.791 | 0.656 | 0.938 | 0.469 |
| lsa | 32 | 0.719 | 0.781 | 0.875 | 0.784 | 0.625 | 0.906 | 0.219 |
| keyword | 32 | 0.750 | 0.812 | 0.812 | 0.781 | 0.656 | 0.938 | 0.375 |
| tfidf | 32 | 0.750 | 0.812 | 0.812 | 0.781 | 0.656 | 0.938 | 0.188 |
| bm25 | 32 | 0.719 | 0.812 | 0.812 | 0.766 | 0.656 | 0.938 | 0.219 |
| random | 32 | 0.000 | 0.125 | 0.219 | 0.160 | 0.031 | 0.250 | 0.219 |

## Experiment 3: threshold sweep

Source: `results/exp3_threshold_sweep.csv`

| threshold | accepted_answerable | accepted_and_right_passage | abstained_when_unanswerable | balanced_accuracy | end_to_end_success |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.812 | 0.812 | 0.250 | 0.531 | 0.700 |
| 0.10 | 0.812 | 0.812 | 0.250 | 0.531 | 0.700 |
| 0.15 | 0.812 | 0.812 | 0.250 | 0.531 | 0.700 |
| 0.20 | 0.781 | 0.781 | 0.750 | 0.766 | 0.775 |
| 0.25 | 0.719 | 0.719 | 0.750 | 0.734 | 0.725 |
| 0.30 | 0.688 | 0.688 | 0.750 | 0.719 | 0.700 |
| 0.35 | 0.625 | 0.625 | 0.875 | 0.750 | 0.675 |
| 0.40 | 0.562 | 0.562 | 0.875 | 0.719 | 0.625 |
| 0.45 | 0.500 | 0.500 | 0.875 | 0.688 | 0.575 |
| 0.50 | 0.344 | 0.344 | 1.000 | 0.672 | 0.475 |

## Experiment 4: filtering

Source: `results/exp4_filtering.csv`

| index | questions | share_top3_with_obsolete_or_restricted |
| --- | --- | --- |
| unfiltered | 42 | 0.19 |
| filtered (public, current) | 42 | 0.00 |

## Experiment 5: preprocessing (benchmark)

Source: `results/exp5_preprocessing_ablation.csv`

| stopwords_removed | stemming | method | hit1 | hit3 | mrr | paraphrase_hit3 |
| --- | --- | --- | --- | --- | --- | --- |
| TRUE | TRUE | tfidf | 0.750 | 0.812 | 0.781 | 0.625 |
| TRUE | TRUE | bm25 | 0.719 | 0.812 | 0.766 | 0.625 |
| TRUE | TRUE | hybrid | 0.719 | 0.812 | 0.791 | 0.625 |
| TRUE | FALSE | tfidf | 0.688 | 0.719 | 0.703 | 0.438 |
| TRUE | FALSE | bm25 | 0.656 | 0.719 | 0.688 | 0.438 |
| TRUE | FALSE | hybrid | 0.656 | 0.719 | 0.728 | 0.438 |
| FALSE | TRUE | tfidf | 0.750 | 0.844 | 0.811 | 0.688 |
| FALSE | TRUE | bm25 | 0.750 | 0.875 | 0.815 | 0.750 |
| FALSE | TRUE | hybrid | 0.719 | 0.875 | 0.820 | 0.750 |
| FALSE | FALSE | tfidf | 0.656 | 0.781 | 0.736 | 0.562 |
| FALSE | FALSE | bm25 | 0.688 | 0.812 | 0.755 | 0.625 |
| FALSE | FALSE | hybrid | 0.719 | 0.781 | 0.784 | 0.562 |

## Experiment 6: known-item retrieval on the real PDF

Source: `results/exp6_knownitem_summary.csv`

| method | n | hit1 | hit3 | hit5 | mrr | hit3_lo | hit3_hi | ms_per_query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 100 | 0.96 | 1.00 | 1.00 | 0.977 | 1.00 | 1.0 | 0.35 |
| keyword | 100 | 0.92 | 1.00 | 1.00 | 0.953 | 1.00 | 1.0 | 0.47 |
| hybrid | 100 | 0.90 | 0.98 | 1.00 | 0.945 | 0.95 | 1.0 | 1.77 |
| tfidf | 100 | 0.86 | 0.99 | 0.99 | 0.923 | 0.97 | 1.0 | 1.39 |
| lsa | 100 | 0.77 | 0.97 | 0.99 | 0.873 | 0.93 | 1.0 | 1.15 |
| random | 100 | 0.01 | 0.05 | 0.11 | 0.076 | 0.01 | 0.1 | 0.10 |

## Experiment 7: chunking on the real PDF

Source: `results/exp7_chunking_ablation.csv`

| config | method | n_chunks | avg_chunk_words | storage_overhead | hit1 | hit3 | mrr | build_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint: 1000 chars, no overlap | tfidf | 191 | 125 | 0.004 | 0.84 | 0.97 | 0.906 | 0.560 |
| checkpoint: 1000 chars, no overlap | bm25 | 191 | 125 | 0.004 | 0.95 | 0.98 | 0.966 | 0.560 |
| checkpoint: 1000 chars, no overlap | hybrid | 191 | 125 | 0.004 | 0.90 | 0.97 | 0.940 | 0.560 |
| sentence 50w / 0 overlap | tfidf | 609 |  40 | 0.019 | 0.96 | 0.99 | 0.976 | 3.516 |
| sentence 50w / 0 overlap | bm25 | 609 |  40 | 0.019 | 0.96 | 0.99 | 0.978 | 3.516 |
| sentence 50w / 0 overlap | hybrid | 609 |  40 | 0.019 | 0.93 | 0.98 | 0.958 | 3.516 |
| sentence 100w / 20 overlap | tfidf | 392 |  86 | 0.420 | 0.91 | 0.98 | 0.946 | 1.534 |
| sentence 100w / 20 overlap | bm25 | 392 |  86 | 0.420 | 0.94 | 0.99 | 0.966 | 1.534 |
| sentence 100w / 20 overlap | hybrid | 392 |  86 | 0.420 | 0.90 | 0.97 | 0.939 | 1.534 |
| sentence 150w / 30 overlap | tfidf | 246 | 126 | 0.304 | 0.86 | 0.99 | 0.923 | 0.769 |
| sentence 150w / 30 overlap | bm25 | 246 | 126 | 0.304 | 0.96 | 1.00 | 0.977 | 0.769 |
| sentence 150w / 30 overlap | hybrid | 246 | 126 | 0.304 | 0.90 | 0.98 | 0.945 | 0.769 |
| sentence 300w / 60 overlap | tfidf | 123 | 224 | 0.157 | 0.74 | 0.97 | 0.851 | 0.322 |
| sentence 300w / 60 overlap | bm25 | 123 | 224 | 0.157 | 0.92 | 0.99 | 0.956 | 0.322 |
| sentence 300w / 60 overlap | hybrid | 123 | 224 | 0.157 | 0.80 | 0.97 | 0.883 | 0.322 |

## Experiment 7b: preprocessing on the real PDF

Source: `results/exp7b_preprocessing_real_pdf.csv`

| stopwords_removed | stemming | method | hit1 | hit3 | mrr |
| --- | --- | --- | --- | --- | --- |
| TRUE | TRUE | tfidf | 0.86 | 0.99 | 0.923 |
| TRUE | TRUE | bm25 | 0.96 | 1.00 | 0.977 |
| TRUE | TRUE | hybrid | 0.90 | 0.98 | 0.945 |
| TRUE | FALSE | tfidf | 0.89 | 0.99 | 0.941 |
| TRUE | FALSE | bm25 | 0.96 | 1.00 | 0.977 |
| TRUE | FALSE | hybrid | 0.90 | 0.98 | 0.943 |
| FALSE | TRUE | tfidf | 0.86 | 0.99 | 0.925 |
| FALSE | TRUE | bm25 | 0.96 | 1.00 | 0.980 |
| FALSE | TRUE | hybrid | 0.87 | 0.99 | 0.931 |
| FALSE | FALSE | tfidf | 0.89 | 0.99 | 0.941 |
| FALSE | FALSE | bm25 | 0.97 | 1.00 | 0.985 |
| FALSE | FALSE | hybrid | 0.91 | 0.99 | 0.946 |

## Experiment 8: generated answers (held-out)

Source: `results/exp8_generation_summary.csv`

| condition | correct_all | correct_answerable | abstained_unanswerable | appropriate_abstention | cites_correct_passage | fabricated_citations | groundedness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| extractive | 0.667 | 0.75 | 0.5 | 0.75 | 0.929 | 0 | 1 |

## Experiment 8: RAG vs LLM-only

_Not run (needs the real PDF or Ollama)._

## Experiment 9: held-out end-to-end outcomes

Source: `results/exp9_heldout_outcomes.csv`

| question_set | n | correct_retrieval | retrieval_miss | false_abstain | correct_abstain | false_accept | end_to_end_success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tuning set (40, used to choose settings) | 40 | 25 | 0 | 7 | 6 | 2 | 0.775 |
| held-out set (24, never used for tuning) | 24 | 13 | 1 | 2 | 4 | 4 | 0.708 |

## Experiment 10: sources of error (held-out)

Source: `results/exp10_failure_sources.csv`

| source_of_error | Freq | answer_mode |
| --- | --- | --- |
| generation |  1 | extractive |
| ok | 16 | extractive |
| retrieval |  1 | extractive |
| threshold |  6 | extractive |

## Interpretation of Experiments 6-7

- Experiment 6: best method on the real PDF is bm25 (MRR 0.977, recall@3 1.00, 95% CI 1.00-1.00); keyword baseline MRR 0.953; random MRR 0.076.
- Experiment 6: significant vs keyword (MRR): tfidf - keyword -0.030 [not significant]; bm25 - keyword +0.023 [significant]; hybrid - keyword -0.008 [not significant].
- Experiment 7: best chunking is 'sentence 50w / 0 overlap' with bm25 (MRR 0.978). Our setting (150w/30, hybrid) scores MRR 0.945; the checkpoint's 1000-char slices score 0.940.
- Experiment 7: configurations within 0.02 MRR of the best: checkpoint: 1000 chars, no overlap; sentence 50w / 0 overlap; sentence 100w / 20 overlap; sentence 150w / 30 overlap.
- Experiment 7b: default preprocessing (stop words removed + stemming, hybrid) MRR 0.945; best combination is stopwords_removed=FALSE, stemming=FALSE with bm25 (MRR 0.985).

