# Retail Intelligence AI — final submission and deployment

**Course:** QM 389 | **Author:** Wen Kong | **Main research question:** How can an online retailer identify distinct, actionable customer segments from historical purchasing behavior using RFM-based K-means clustering?

## What is complete

- The historical 2018–2022 dataset was aggregated to 5,026 customers.
- K-means models were compared for K=2–8, with log1p and standardized RFM variables, a correlation-adjusted design, silhouette and multi-seed stability checks.
- The final model uses K=2, sample silhouette 0.3899, mean multi-seed adjusted Rand index 0.9987.
- Duplicate sensitivity: 11,361 exact full-eight-field matches in the historical period; removing all of them would reduce observed item spending 0.41%, with model agreement ARI 0.9976.
- A Streamlit interface includes dashboard, segment explorer, customer lookup, model-powered what-if simulator, grounded marketing advisor, and model audit.

## Required public deployment — not performed by this package

**There is no verified public app URL in this package.** The student must complete the following steps on their own Streamlit / GitHub account and record a genuine live demo. Do not submit an invented URL or a recorded simulation.

### Quickest deployment: Streamlit Community Cloud

1. Create a GitHub repository, e.g. `retail-intelligence-ai`.
2. Upload the SMALL deployment files at the repository root: `app.py`, `requirements.txt`, `customer_segments.csv`, `segment_summary.csv`, `model_comparison.csv`, `analysis_results.json`, `model_artifact.joblib`. You do **not** need to place the 299MB source file or 77MB cleaned purchase file in the app repository.
3. Visit https://share.streamlit.io/ and use **Create app** / **Deploy an app** from your GitHub repository. Set main file path to `app.py`.
4. Wait for deployment to finish; open the public `https://...streamlit.app` link and verify all five tabs.
5. Optional for actual LLM-generated wording: add a Streamlit secret named `GEMINI_API_KEY` in the app settings (the program calls Google Gemini). Without it the marketing advisor uses a working, grounded local response mode. Do not commit API keys to GitHub.
6. Open `Customer_Segmentation_Final_With_Notes.pptx`, replace the URL placeholder on slide 13 with the actual app link, and export a fresh PDF. This is a **necessary step before submission**.
7. Record the video presentation, showing the real live app and following the speaker notes. Keep it under 20 minutes. Upload the video and updated PDF to Brightspace.

### Local test

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the URL displayed by Streamlit, normally `http://localhost:8501`.

### Live demo sequence for the video

1. **Overview:** Explain that 5,026 historical sampled buyers were divided into two groups; point to customer count and spending concentration.
2. **Segment explorer:** Compare median Recency, Frequency and Monetary values, and select Monetary to show boxplots.
3. **Customer / simulator:** Select an anonymized customer ID. Change example inputs and show a **new model assignment**. Explain this is a classification of an illustrative feature vector, not a forecast of marketing effects.
4. **Marketing advisor:** Ask “Which segment should we consider for re-engagement?” and point to sourced segment stats and limitations. If no Gemini key is connected, demonstrate the deterministic grounded fallback truthfully.
5. **Model audit:** Show the silhouette comparison (K=2–8), ARI stability, and duplicate sensitivity note.
6. Conclude with the decision support benefit and limitations.

## Data/feature definitions

- `Recency`: days from latest observed shopping date to 2022-12-31.
- `Frequency`: number of **distinct purchase dates**, not number of orders.
- `Monetary`: sum of reported item price × quantity; no refunds, promotions, costs, or profits verified.
- `Survey ResponseID`: anonymized respondent/customer key.
- Primary source: *Open E-commerce 1.0* / Amazon purchase histories; https://www.nature.com/articles/s41597-024-03329-6

## Professor feedback addressed

| Midterm feedback | Final response |
| --- | --- |
| Missing Gantt dates and milestones | Calendar dates and deliverable milestones appear in final slide 13. Replace placeholder URL after publication. |
| Unresolved duplicate handling | Whole-record check and deletion sensitivity quantified; retain in primary due to missing order IDs. |
| No decision on transformations and scaling | `log1p` + StandardScaler; F/M weights 0.7071; equal-weight and two-feature sensitivity variants compared. |
| Why unsupervised / K-means? | No target outcome labels; K-means is explainable, reproducible, scalable on customer RFM. |
| RQ to output mapping | One core RQ: cluster assignments → model metrics → segment profiles → decision tool. |
| F–M correlation 0.89 | Combined weight reduced; comparisons disclosed. |

## Major limitations

- The sample is historical and survey-linked, not representative of all present-day Amazon customers.
- Statistical stability means assignments agree across seed choices, **not** out-of-sample predictions or campaign effectiveness.
- K-means depends on the chosen features, weights and K; the segments are not objective facts about buyers.
- No formal order IDs means exact duplicate rows may be genuine repeated item purchases.
- No causal marketing outcome labels; all marketing actions are hypotheses to be tested.

## Package files

- `app.py`, `requirements.txt`, `model_artifact.joblib`
- `customer_segments.csv` — **small app-ready dataset** (customer ID and RFM + cluster)
- `customer_rfm.csv` — RFM-only dataset
- `segment_summary.csv`, `model_comparison.csv`, `analysis_results.json`
- `FINAL_PROMPT_ENGINEERED.txt`
- `analyze.py`, `prepare_model.py` — reproducibility scripts; `analyze.py` needs original `amazon-purchases.csv` at `/mnt/data/` in the provided environment; change `ROOT` to local path to rerun elsewhere.
- `Customer_Segmentation_Final_With_Notes.pptx` and PDF (URL placeholder until deployment)

## Final Brightspace checklist

- [ ] Updated PDF deck with the actual public link
- [ ] Video of **actual deployed app** demonstration, under 20 minutes (unless in-person approved)
- [ ] Public deployment URL works without logging into your developer account
- [ ] `app.py`
- [ ] `requirements.txt`
- [ ] Dataset used: `customer_segments.csv` as the deployed dataset; `amazon_transactions_cleaned.csv` available separately for source preparation evidence
- [ ] `FINAL_PROMPT_ENGINEERED.txt`

**Deadline given in the assignment:** December 15, 2026, end of day.
