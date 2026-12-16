# HidupSihat KSOM Recommender (STINK3014 A2, Task 5)

**Live app:** https://hidupsihat-ksom-app-y6gsbauarsbe9vshjwdkca.streamlit.app/  
**Source:** https://github.com/strangerr9/hidupsihat-ksom-app

Streamlit web app. Enter a customer's 8 lifestyle values -> the trained Kohonen SOM finds the
best-matching neuron -> customer group -> recommended programme(s) + personal notes.

Tabs: **New customer** (form + buttons for brief customers A-D, SOM map with the BMU star, z-score profile),
**Customer groups** (labels, sizes, centroids, programmes), **Batch (CSV)** (upload many customers, download results),
**How it works**.

Labels, descriptions and programmes are read from `model/ksom_model.json`. Nothing is hardcoded.

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `hs_model.py` | Copied from `../code`: `load_model()` / `predict()` (numpy only) |
| `model/ksom_model.json` | Trained SOM, scaler, neuron->cluster map, labels, programmes |
| `requirements.txt` | streamlit, numpy, pandas, plotly |
| `sync_model.py` | Copies the latest model + hs_model.py from `../code` after you re-run with your LLM labels |

## 1. Run locally (Windows / Mac / WSL)
```bash
cd gui
python -m venv venv
venv\Scripts\activate          # Mac/WSL: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py           # opens http://localhost:8501
```

## 2. After you get the final LLM labels
```bash
cd ../code
copy labels_override.example.json labels_override.json    # Mac/WSL: cp ...  then edit the labels
python hidupsihat_clustering.py --tasks 2 3 4
cd ../gui
python sync_model.py ../code
```

## 3. Deploy to Streamlit Community Cloud (free public link)
1. Create a **public** GitHub repo, e.g. `hidupsihat-ksom-app`.
2. Upload the *contents* of this `gui` folder to the repo root (app.py, hs_model.py, model/, requirements.txt, .streamlit/).
   Easiest: on GitHub click **Add file -> Upload files**, drag the files and the `model` folder in, then **Commit**.
   Or with git:
   ```bash
   git init && git add . && git commit -m "HidupSihat KSOM recommender"
   git branch -M main
   git remote add origin https://github.com/<your-username>/hidupsihat-ksom-app.git
   git push -u origin main
   ```
3. Go to https://share.streamlit.io -> sign in with GitHub -> **Create app** -> **Deploy a public app from GitHub**.
4. Repository: `<your-username>/hidupsihat-ksom-app`, Branch: `main`, Main file path: `app.py`.
   Optional custom URL, e.g. `hidupsihat-ksom`. Python version 3.12 under Advanced settings is fine.
5. Click **Deploy**. First build takes about 2-3 minutes. Your link looks like `https://hidupsihat-ksom.streamlit.app`.
6. Updating later: push a new `model/ksom_model.json` (after step 2) and the app redeploys by itself.

Note: free apps sleep after a few days with no visitors. Open the link the day before submission (and before the
lecturer marks) and click "Yes, get this app back up" if it is asleep.

## For the report (Task 5)
- 5a/5b: screenshots in `screenshots/` (customer B prediction, group overview). Take your own from the live link too.
- 5c: put the Streamlit link and the GitHub repo link in the report.
- Test values: A -> Cluster 3, B -> Cluster 4 (flagged unusual), C -> Cluster 3, D -> Cluster 2 (Workout_Freq 8 flagged).
  These match `../code/results/t3_new_customers.csv`.
