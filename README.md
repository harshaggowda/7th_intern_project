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

The **Literature assistant** works on held-out cases and uploaded predictions. It searches 12 curated PubMed summaries locally using TF-IDF and retrieves up to three matching sources per question. The paper collection is in `data/literature.json`.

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

With both providers configured, the app uses Gemini. Clicking **Explain with AI** sends the question, prediction summary, and retrieved passages to the selected API. For a held-out case, the context also contains the public cell-line ID and cancer type. Uploaded RNA values stay local. The app checks the citation IDs in the answer and displays the cited paper titles and PubMed links immediately below it. **Find papers** works locally. If generation is unavailable, the matching papers are displayed. Sample-specific mechanisms remain unverified by the RNA models.
