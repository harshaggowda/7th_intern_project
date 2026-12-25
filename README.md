# Nutlin-3a Response Explorer

**Internship project:** Reliable Prediction of Cancer Cell-Line Drug Sensitivity from Gene-Expression Data Using Machine Learning and an Evidence-Grounded GenAI Assistant.

The app studies Nutlin-3a (−) across 943 matched laboratory cell lines. Baseline RNA expression is the input to the predictive models. A separate cancer-type-only model is included for comparison.

## Start on Windows

1. Extract the whole ZIP into one folder.
2. Install Python 3.12 and put it on PATH if it is unavailable.
3. Double-click `START_WINDOWS.bat`. First launch installs dependencies into a local environment, which needs internet access. Leave the terminal open while you use the app. If the browser does not open, visit <http://127.0.0.1:8050>.

If you already installed the earlier Response Explorer, let that installation finish. Stop the app with Ctrl+C, then extract this ZIP into that same folder and replace the matching files. Leave its `.venv` directory in place. Start the app again with the same launcher to reuse the installation.

For VS Code or other platforms, open a terminal in this folder and run these commands in a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements.txt
python app.py --open-browser
```

## Present the demo

1. **Explore cases.** Start with `SIDM01139`. Show the predicted class and numeric LN_IC50. Select **Reveal lab result** to show the measured value. The comparison uses stored held-out predictions for that cell line. Under **Literature assistant**, type a question and choose **Explain with AI**. The answer appears above clickable references to the papers it cites. Use **Find papers** for local search.
2. **Benchmarks.** Show the common five-fold comparison, classification confusion matrix, and measured-versus-predicted regression plot. The best internal results were 78.90% accuracy and 0.861 ROC-AUC for classification, and MAE 0.857 and R² 0.605 for regression. There is no external validation in this package.
3. **Predict from RNA.** Select **Run bundled example** to verify the two final trained ensembles work end to end. The example is from the training cohort and is a software demonstration. For another cell line, download the gene template and fill in the 1,549 required Cell Model Passports gene IDs with baseline expression on the same scale as the original RNA CSV. The app needs one profile in two columns, `gene_id,expression`. Cancer type and measured drug response are unnecessary for predicting a new profile.

The classification score is used with a fitted decision threshold. The app does not interpret it as a calibrated probability. The lab value is revealed only in the held-out case view. The benchmark scores describe the held-out evaluation, and the saved ensembles were refitted after evaluation on all 943 matched lines using the most frequent settings selected in the benchmark folds.

## Reproduce the training

The model bundle in `models/nutlin.joblib` already contains the fitted estimators, selected gene IDs, and serving settings. Load only the bundle provided with this project. The two original datasets are needed for retraining.

```sh
python nutlin_benchmark.py path/to/rna.csv path/to/gdsc2.xlsx
python nutlin_regression.py path/to/rna.csv path/to/gdsc2.xlsx
python train_models.py path/to/rna.csv path/to/gdsc2.xlsx
```

The refit uses the included tuning tables from the reported benchmarks. After changing the benchmark inputs or methods, update those tables and rebuild the data used in the dashboard before comparing results. The full per-fold reports and held-out prediction tables are also available in the separately delivered benchmark packages.

## AI explanations and cited papers

The **Literature assistant** works on held-out cases and uploaded predictions. It searches a local library of **201 papers** — 12 hand-written curated summaries plus 189 PubMed abstracts harvested across four topics (drug mechanism, resistance biology, expression-based prediction, pharmacogenomic resources). The library is in `data/corpus.json`; the curated entries stay pinned in `data/literature.json`.

### How retrieval works

Each question is scored two ways and the scores are blended (65% dense, 35% lexical):

- **Dense.** Passages are embedded once with `gemini-embedding-001` and cached in `data/embeddings.npz`. The app embeds only the question at query time, so a demo costs one short API call per question.
- **Lexical.** A TF-IDF index over title, MeSH keywords, and abstract, with bigrams.

Without an API key the assistant falls back to lexical search alone and stays completely offline. The header line above the assistant always states which mode is active.

The embedding cache is keyed to a fingerprint of the corpus, so editing or re-harvesting papers invalidates it automatically. The app rebuilds it in a background thread on startup when a key is present; you can also build it explicitly:

```sh
python nutlin_retrieval.py --build          # embed and cache the corpus
python nutlin_retrieval.py --query "why does MDM2 amplification matter"
```

### Grounding in the selected cell line

Retrieval is tied to the case you are looking at, not to Nutlin-3a in general. Selecting a held-out case builds a context from `data/cell_lines.json`, which maps each Sanger model ID to its real identity from the Cell Model Passports model list — so SIDM01139 is known to be **PANC-02-03**, a pancreatic adenocarcinoma, MSS, adherent. All 943 held-out lines are named.

That context shapes three things:

1. **Query expansion.** The question is augmented with the line's tumour subtype before embedding, so "why is this resistant?" is read as a question about pancreatic adenocarcinoma.
2. **Case boosting.** Passages mentioning the cell line name, its synonyms, the tumour subtype or the tissue are promoted (+0.30 for a name, +0.12 for a tumour type, +0.07 for a tissue). Papers that matched this way carry a `mentions …` badge.
3. **Answer framing.** The model receives the line's name, tissue, subtype, MSI status, predicted class, score, predicted LN_IC50, and **how accurate the ensembles were on held-out lines of that same cancer type**, and is told to name the tumour type and to flag when the retrieved studies are about a different one.

The practical effect: the same question returns different papers per line — pancreatic pharmacogenomics for PANC-02-03, MDM2 degradation in melanoma for M14, a colorectal MDM2 inhibitor study for NCI-H747.

Uploaded RNA profiles have no cell-line identity, so they are grounded on the predicted class alone. The app says so rather than implying otherwise.

Rebuild the identity table after changing the held-out cases:

```sh
curl -o model_list.csv.gz https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz
gunzip model_list.csv.gz
python build_cell_lines.py model_list.csv
```

### Using the assistant

The panel is deliberately plain: an ask box, suggested questions, and the papers.

1. **Ask a question** about the selected cell line, or click one of the suggestions.
2. **Suggested questions are generated for the case.** When a cell line is selected the app asks the model for four or five questions a student would usefully ask about *that* line — its tumour type, why it might respond as predicted, and how far the prediction can be trusted. They are cached per cell line, so re-selecting is instant. Without an API key, or if generation fails, the app falls back to locally composed questions built from the same case data and labels them "suggested locally".
3. **Up to four papers** are returned per question, each with a relevance bar, topic badge and expandable abstract.
4. **Follow-ups** accumulate in a thread; the last six turns are sent back as context, so "and how was that measured?" works without restating. **Clear thread** starts over.

**Ask** generates a cited answer; **Find papers** does local retrieval only, with no API call.

Live PubMed search still exists in the backend (`scope_source: "pubmed"` on `/api/evidence`), but it is no longer exposed in the UI. It searches the cell line by name, then the tumour subtype, always constrained to Nutlin/MDM2 terms, and falls back to the local corpus when no such paper exists.

### Rebuilding the corpus

```sh
python build_corpus.py --target 170
```

This queries PubMed for sixteen topical searches, keeps records with abstracts of at least 350 characters, de-duplicates by PMID, and writes `data/corpus.json`. The curated twelve are always preserved. Re-run `python nutlin_retrieval.py --build` afterwards to refresh the embeddings.

### Gemini setup on Windows

Stop any running copy of the app. Open PowerShell in the extracted project folder and run:

```powershell
.\START_WINDOWS.bat --gemini
```

Enter your Gemini API key at the prompt. PowerShell masks the key and the launcher keeps it in the app's session environment. The default model is [Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite). Set `GEMINI_MODEL` before launch if you need to use a different text model available to your key.

On other platforms, set `GEMINI_API_KEY` in your session before running `python app.py --open-browser`.

### OpenAI setup on Windows

To use an OpenAI model, set `OPENAI_API_KEY` and `OPENAI_MODEL` before starting the app. In Windows PowerShell, you can enter the key without displaying it in the terminal.

```powershell
$secret = Read-Host 'OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [PSCredential]::new('api', $secret).GetNetworkCredential().Password
$env:OPENAI_MODEL = Read-Host 'Model name enabled for your API account'
.\START_WINDOWS.bat
```

The same key is used for embeddings. On the first launch after a corpus change, the app embeds all 201 passages in the background; the terminal prints `Embedded 201 literature passages for hybrid search.` when the cache is ready. Until then the assistant uses keyword search.

With both providers configured, the app uses Gemini. Clicking **Explain with AI** sends the question, prediction summary, and retrieved passages to the selected API. For a held-out case, the context also contains the public cell-line ID and cancer type. Uploaded RNA values stay local. The app checks the citation IDs in the answer and displays the cited paper titles and PubMed links immediately below it. **Find papers** works locally. If generation is unavailable, the matching papers are displayed. Sample-specific mechanisms remain unverified by the RNA models.
