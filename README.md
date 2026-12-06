# Military Document RAG AI

**Ryan Mills and Naomi Furman | CS 471 | Final Project**

A Retrieval-Augmented Generation (RAG) model written in R that lets users ask questions about military documents and get answers with citations (document, page, similarity score). If the documents do not contain enough information, the model says so instead of guessing.


---

## Table of Contents

1. [How the Model Works](#how-the-model-works)
2. [Obtaining the Military PDF (Authorized Access)](#obtaining-the-military-pdf-authorized-access)
3. [Requirements](#requirements)
4. [Setup and Reproducibility Instructions](#setup-and-reproducibility-instructions)
5. [Asking Questions](#asking-questions)
6. [What the Script Produces](#what-the-script-produces)
7. [Reported Results (and the CSVs They Come From)](#reported-results-and-the-csvs-they-come-from)
8. [Automated Tests](#automated-tests)
9. [Limitations](#limitations)
10. [Future Work](#future-work)

---

## How the Model Works

**Offline phase (runs once, before any question):**

1. **Read PDFs** from the `Documents/` folder, page by page, so citations have accurate page numbers.
2. **Chunk** each page into ~150-word sections of complete sentences with ~30 words of overlap. Chunks never cross a page boundary.
3. **Filter** outdated and restricted documents *before* any search happens, so the model never sees them.
4. **Preprocess** text (lowercase, remove punctuation, remove filler words, group word forms such as "inspection"/"inspections") and build the search indexes.

**Online phase (every question):**

1. The question is compared to every chunk using one of seven search methods: Random (baseline), Keyword (baseline), TF-IDF, BM25, LSA, Dense Embeddings (requires Ollama), and Hybrid.
2. If the best similarity score is below **0.20**, the model replies: *"The provided documents do not answer this question."*
3. Otherwise, the top 3 chunks are sent to a local Llama 3.2 model through Ollama, which writes a cited answer. If Ollama is unavailable, the model falls back to returning the three most relevant sentences directly from the documents (extractive mode).

---

## Obtaining the Military PDF (Authorized Access)

The real-document experiments (Experiments 6 and 7) and the demo questions use **AFCWI 36-3501, *Cadet Standards and Duties*** (01 August 2025 version). **This file is not distributed with this repository and must not be committed to GitHub.**

To run those parts you must obtain your own copy through an authorized channel:

1. **Confirm you are authorized.** Check the document's distribution statement on its cover page. Only use the file if you are cleared to access it under that statement.
2. **Get it from an official source**, such as:
   - the official Air Force publications site (e-Publishing, <https://www.e-publishing.af.mil>), if the document is publicly releasable; or
   - your course instructor or unit, through the official course/unit distribution channel, if it is access-restricted.
3. **Use only unclassified, text-based PDFs.** Do not use classified material, and do not use scanned/image-only PDFs (the model cannot read them).
4. **Do not redistribute it.** Place the PDF in your local `Documents/` folder only. The `.gitignore` in this repo excludes `Documents/*.pdf` so it is not uploaded by accident.
5. **Check the output files before sharing.** Saved result files (for example, the auto-generated queries in Experiment 6 and retrieved passages) contain short excerpts of the PDF. If the document is not publicly releasable, do not post those files publicly.

**No PDF? You can still run most of the project.** The labeled benchmark (Test Set A) uses a small *fictional* cadet-standards collection that is built into the script, so Experiments 1-5 and all 17 unit tests run without any military PDF. Only Experiments 6-7 and real-document questions need it.

> Recommended `.gitignore` entries:
> ```
> Documents/*.pdf
> .Rhistory
> .RData
> ```

---

## Requirements

| Item | Required? | Notes |
|---|---|---|
| R (4.x) and RStudio | Yes | Tested with: **[fill in R version]** |
| R packages `pdftools`, `httr`, `jsonlite` | Yes | Install with `install.packages(c("pdftools", "httr", "jsonlite"))` |
| An authorized, unclassified, text-based military PDF | For Exp. 6-7 and real questions | See above |
| [Ollama](https://ollama.com) with `llama3.2` | Optional | Needed for generated answers |
| Ollama embedding model **[fill in model name]** | Optional | Needed only for the Dense Embeddings method |

Ollama is optional. If it is missing or not running, the script prints what needs to be fixed and keeps running in extractive mode. Dense Embeddings (and any Hybrid behavior that depends on it) will not be available in that case.

---

## Setup and Reproducibility Instructions

1. **Clone or download** this repository.
2. **Open the R script** (`[script filename].R`) in RStudio.
3. **Set the working directory** to the folder containing the script: *Session > Set Working Directory > To Source File Location*.
4. **Create a folder named `Documents`** in that folder and put your authorized PDF in it (optional, see above).
5. *(Optional)* **Set up Ollama:**
   ```
   ollama pull llama3.2
   ollama pull [embedding model name]
   ```
   Make sure the Ollama app/service is running before step 6.
6. **Click Source** (or run `source("[script filename].R")`). The script will, in order:
   1. run the 17 unit tests (the script **stops** if any test fails),
   2. check whether Ollama and the required models are available,
   3. read and chunk the PDFs,
   4. run Experiments 1-8 (those needing a missing PDF or Ollama are skipped with a message),
   5. save all tables and figures.

**Reproducibility details**

- A fixed random seed (`[seed value]`) is set at the top of the script. Repeated runs give identical accuracy numbers; only the timing columns vary between runs.
- All main settings (chunk size = 150 words, overlap = 30 words, top-k = 3, similarity threshold = 0.20) are in one settings block at the top of the script. Change them there and re-run to repeat any experiment.
- Expected runtime: **[fill in]** without Ollama, **[fill in]** with Ollama.
- Results that depend on the PDF (Experiments 6 and 7) will only match the numbers below if you use the same file: *AFCWI 36-3501, Cadet Standards and Duties, 01 August 2025*.

---

## Asking Questions

After sourcing the script, type questions in the RStudio Console:

```r
ask_rag("What are the responsibilities of cadets?")
ask_rag("How do I request a parking permit?")   # not in the documents; should be refused
```

Each answer shows the question, search method, top-k, the answer, a source list (document, page, version/status, score), and the approximate prompt size in tokens.

---

## What the Script Produces

Results are saved to the output folder **`[results folder name]/`**:

| File | Contents |
|---|---|
| `[exp1 file].csv` | Experiment 1: search method comparison |
| `[exp2 file].csv` | Experiment 2: number of retrieved passages |
| `[exp3 file].csv` | Experiment 3: similarity threshold |
| `[exp4 file].csv` | Experiment 4: outdated/restricted filtering |
| `[exp5 file].csv` | Experiment 5: preprocessing ablation |
| `[exp6 file].csv` | Experiment 6: real-document retrieval |
| `[exp7 file].csv` | Experiment 7: chunk-size comparison |
| `[exp8 file].csv` | Experiment 8: Ollama answer quality (only if Ollama is running) |
| `*.png` | Figures |

*(Replace the bracketed names with the actual filenames your script writes.)*

---

## Reported Results (and the CSVs They Come From)

Every number below is copied from the saved CSV listed in the "Source file" column, from a single run with the fixed seed. If you re-run the script and get different accuracy numbers, please open an issue.

### Experiment 1: Search methods (32 answerable questions)

| Method | Recall@1 | Recall@3 | Recall@5 | MRR | Time/question |
|---|---|---|---|---|---|
| Hybrid | 72% | 81% | 88% | 0.79 | 0.4 ms |
| LSA | 72% | 78% | 88% | 0.78 | 0.3 ms |
| Keyword | 75% | 81% | 81% | 0.78 | 0.2 ms |
| TF-IDF | 75% | 81% | 81% | 0.78 | 0.1 ms |
| BM25 | 72% | 81% | 81% | 0.77 | 0.1 ms |
| Random | 0% | 13% | 22% | 0.16 | 0.1 ms |

Source file: `[exp1 file].csv`. The 95% CI for Recall@3 is roughly 66-94% for most methods, so the differences between non-random methods are **not** statistically significant on this small test set. All non-random methods get ~100% Recall@3 on the 16 keyword-style questions but only ~56-63% on the 16 reworded questions.

### Experiment 3: Similarity threshold

| Threshold | Correctly answered | Correctly refused | Balanced accuracy |
|---|---|---|---|
| 0.10 | 81% | 25% | 53% |
| 0.15 | 81% | 25% | 53% |
| **0.20** | **78%** | **75%** | **77%** |
| 0.25 | 72% | 75% | 73% |
| 0.35 | 63% | 88% | 75% |
| 0.50 | 34% | 100% | 67% |

Source file: `[exp3 file].csv`. The threshold was chosen on the same 40 questions it was evaluated on, so 77% is optimistic.

### Experiment 4: Filtering outdated/restricted documents

| Setting | Questions returning outdated/restricted passages in top 3 |
|---|---|
| Without filtering | 19% (**[x] of [N]** questions) |
| With filtering | 0% |

Source file: `[exp4 file].csv`.

### Experiment 5: Preprocessing ablation (Recall@3)

| Filler removed | Word forms grouped | TF-IDF | BM25 | Hybrid | Hybrid on reworded |
|---|---|---|---|---|---|
| Yes | Yes (default) | 81% | 81% | 81% | 63% |
| Yes | No | 72% | 72% | 72% | 44% |
| No | Yes | 84% | 88% | 88% | 75% |
| No | No | 78% | 81% | 78% | 56% |

Source file: `[exp5 file].csv`.

### Experiments 6 and 7: Real document (requires the PDF)

Experiment 6 (100 auto-generated queries, page-level retrieval, MRR vs. keyword baseline):

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.96 | 1.00 | 1.00 | 0.977 |
| Keyword | 0.92 | 1.00 | 1.00 | 0.953 |
| Hybrid | 0.90 | 0.98 | 1.00 | 0.945 |
| TF-IDF | 0.86 | 0.99 | 0.99 | 0.923 |
| LSA | 0.77 | 0.97 | 0.99 | 0.873 |
| Random | 0.01 | 0.05 | 0.11 | 0.076 |

Only BM25 beat the keyword baseline significantly (MRR difference +0.023, 95% CI 0.005 to 0.047). TF-IDF and Hybrid were not significantly different from keyword. Source file: `[exp6 file].csv`.

Experiment 7 (chunk-size ablation): see `[exp7 file].csv`. The default (150 words / 30 overlap) was kept; smaller chunks (50 words) scored higher on Hit@1/MRR but create 2.5x as many chunks and take longer to build. **[Add one sentence on why 150 was kept, based on the CSV.]**

### Experiment 8: Ollama answer quality

**[Fill in from `[exp8 file].csv`, or state "not completed: see Future Work".]**

---

## Automated Tests

17 tests run automatically at the start of the script, and the script stops if any fails. All 17 pass.

| # | What it checks |
|---|---|
| 1 | Words are cleaned correctly before searching |
| 2 | Similar word forms are grouped |
| 3 | Sentences are split correctly |
| 4 | The correct number of chunks is created |
| 5 | Chunks hold complete sentences with overlap |
| 6 | TF-IDF values are normalized |
| 7 | Rare words get more weight than common words |
| 8 | Cosine similarity is computed correctly |
| 9-10 | Original checkpoint tests (physical training, aircraft maintenance) still pass |
| 11 | Repeated words in a question are counted correctly |
| 12 | Questions with unknown words do not produce unsupported answers |
| 13 | The right number of results is returned, in ranked order |
| 14 | BM25 and Hybrid rank relevant documents correctly |
| 15 | Outdated documents are removed |
| 16 | MRR is computed correctly |
| 17 | Combined rankings and random results behave as intended |

These tests check retrieval and code correctness, not the accuracy of AI-generated answers.

---

## Limitations

- **Different wording:** retrieval still relies mostly on word matching (for example, it struggles to link "beard" with "facial hair"). Without Ollama, about 37-44% of reworded questions were missed.
- **Unanswerable questions:** the 0.20 threshold caught 6 of 8, and a shared unique word can trick it into answering.
- **Small, self-made test set:** 40 questions (32 answerable) written by us; the threshold was tuned and evaluated on the same set.
- **Auto-generated real-document queries** reuse the document's wording, so they favor keyword-style methods and do not reflect how a cadet actually asks questions.
- **PDF reading:** tables, scanned pages, and complex layouts may be read incorrectly or missed.
- **Generated answers can still be wrong** even with citations; always check the cited page.
- **Access control is simulated.** A real deployment would need an approved environment and proper security controls.
- **Scale:** designed for a small number of documents, not thousands.

## Future Work

- Test Ollama-based dense retrieval on reworded questions and complete Experiment 8.
- Write 30-50 realistic cadet questions with hand-labeled answers for the real document.
- Improve answerability detection beyond a single similarity score.
- Chunk by numbered regulation sections for more specific citations.
- Add a step that verifies each generated answer against its cited text.

---

## AI Usage

We used AI tools to help develop and debug code, understand RAG concepts, and organize the write-up. We reviewed and tested the code ourselves. AI conversation logs are linked in the final write-up.
