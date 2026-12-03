# Fashion Outfit Recommender

**DSA 4060XA Recommender Systems, individual project (option 18)**
Arlen Ngahu | Student ID 667855 | United States International University-Africa

In this project I built a recommender for H&M fashion purchases. It suggests ten items a customer is likely to buy next, shows which part of my system suggested each item, and suggests items from other product types to go with a chosen item ("Complete the look"). This README is a short guide to my full report, so you can see quickly what I did and where to find it.

## Start here

| If you want to... | Go to |
|---|---|
| **Try the working system** in your browser | **Live app: https://dsa4060xa-recommender-project-y2kchrgfctvzrpfeefeggp.streamlit.app/** |
| **Read my full explanation** (11 pages) | [`PROJECT_REPORT.pdf`](PROJECT_REPORT.pdf) |
| **Skim my presentation** | [`PRESENTATION.pptx`](PRESENTATION.pptx) |
| **See my analysis and results** | The notebooks in [`notebooks/`](notebooks/) (outputs are already saved, so you can read them on GitHub without running anything) |
| **Run the app on your own PC** | [Option B below](#try-the-app) |

## What I did, in plain words

1. **Problem.** I set out to recommend ten articles that a customer will buy in the next two weeks, and to suggest complementary items for a chosen article.
2. **Data.** I used the public H&M Kaggle data (31.8 million purchases, 1.36 million customers, 104,547 articles). I merged same-day repeat rows, kept the last 12 months, and split the data by time into training, validation and test. I chose my customers and articles using the training period only, so the future never decides what the model can see. This left 45,078 customers and 11,916 articles.
3. **What I found in the data.** The matrix is 99.98% empty, a few articles dominate sales, and about 11% of purchases are repeats or another colour of something the customer already bought.
4. **Baseline.** I started with popularity. I found that popularity over the last three days is 78% more accurate than all-time popularity (NDCG@10 0.0197 against 0.0111), so it became a strong baseline to beat.
5. **Personalised model.** I built item-item collaborative filtering. It covers far more of the catalogue than popularity (73% against 0.1%) but is less accurate, which is why I did not stop there.
6. **Advanced model.** I added latent factors (SVD), content similarity and repurchase, and combined all five with a weighted rank fusion that I tuned on validation. Removing repurchase hurts the most.
7. **Evaluation.** I tested once on the held-out last two weeks, on two tracks (any purchase, and only items never bought before), with bootstrap intervals to check each difference is real.
8. **Outfits.** I trained a "Complete the look" model on same-day baskets. It finds more of a basket than trending items do, but my product-type outfit re-rank added no reliable gain, and I say so in the report.
9. **Responsible use.** I measured popularity bias, performance by age group, filter-bubble risk and cold start, and I discuss privacy and manipulation.

## Main results (test set)

| Track | Best simple baseline | My hybrid | Difference (95% interval) |
|---|---|---|---|
| All purchases, NDCG@10 | 0.0357 (repurchase + popularity) | **0.0396** | +0.0038 (0.0019 to 0.0059) |
| Discovery of new items, NDCG@10 | 0.0202 (popularity) | **0.0269** | +0.0067 (0.0045 to 0.0090) |

NDCG@10 rewards putting items the customer actually bought near the top of the ten recommendations. The values look small because customers buy only a few items out of nearly 12,000 in two weeks, so I compare models with each other rather than judging the raw size. The most important limitation is that 58.9% of test purchases are of items outside my item universe, which only content similarity can reach (Section 7.7 of the report).

## Try the app

The app shows, for a chosen customer, their recent purchases, a **Buy it again** shelf and a **Recommended for you** shelf with a reason for every item. It also has **Complete the look**, a **New customer** view and an **About** tab with my results. The data are real anonymised H&M purchases of 300 customers, stored in `demo_bundle/`, so nothing needs to be downloaded.

**Option A: open the link (no installation).** https://dsa4060xa-recommender-project-y2kchrgfctvzrpfeefeggp.streamlit.app/
If the page says the app is asleep, press the wake-up button and wait a minute.

**Option B: run it on your own PC.** You need Python 3.10 or newer.

```bash
git clone https://github.com/ArlenNgahu/DSA4060XA-Recommender-Project.git
cd DSA4060XA-Recommender-Project
pip install -r app/requirements.txt
streamlit run app/app.py
```

Your browser opens at http://localhost:8501. You can also use *Code > Download ZIP* on GitHub instead of `git clone`.

## Where things are

| Path | What it contains |
|---|---|
| `PROJECT_REPORT.pdf` | My full written report (the best place to understand my decisions) |
| `PRESENTATION.pptx` | My slides, following the same order as the report |
| `app/app.py`, `app/requirements.txt` | The Streamlit prototype and its packages |
| `demo_bundle/` | The small trained-model bundle the app runs from |
| `notebooks/` | The five notebooks, in order (below) |
| `src/` | My reusable code: data preparation (`prepare.py`), models (`recommender.py`, `latent.py`, `hybrid.py`, `outfit.py`), metrics (`evaluation.py`), app logic (`serving.py`, `bundle.py`) |
| `scripts/export_demo_bundle.py` | Creates `demo_bundle/` from my trained model |
| `docs/` | Saved results (`model_comparison_test.csv`, `final_model_settings.json`), my problem statement and outlines |
| `images/` | Figures saved by the notebooks |

**The notebooks, in the order I wrote them**

| Notebook | What it shows | Report section |
|---|---|---|
| `01_data_understanding` | Size and quality of the raw data, popularity concentration, baskets | 2 and 3 |
| `02_eda_and_baseline` | My preparation choices, the filter comparison table, the time split, popularity baselines | 2 to 4 |
| `03_personalized_model` | Item-item collaborative filtering and how it differs from popularity | 5 |
| `04_advanced_model_and_evaluation` | SVD, content, repurchase, the hybrid, test results and significance tests | 6 and 7 |
| `05_outfit_and_responsible_recommendation` | Complete the look, popularity bias, fairness, filter bubbles, cold start | 7.6 and 9 |

## Re-running everything (optional)

The notebooks already contain their outputs, so you do not need to re-run them. To reproduce them from scratch, download the data from the Kaggle competition "H&M Personalized Fashion Recommendations" (this needs a Kaggle account and accepting the competition rules), place `transactions_train.csv`, `articles.csv` and `customers.csv` in `data/raw/`, run `pip install -r requirements.txt`, then run notebooks 01 to 05 in order. The full run takes a while because the transaction file is 3.5 GB. Finally, `python scripts/export_demo_bundle.py` rebuilds the demo bundle.

## Acknowledgements

The data come from H&M Group through Kaggle. I used pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn and Streamlit. I developed the code, notebooks and report with the help of Claude (Anthropic) as a coding and writing assistant, and every result in the report comes from running my code on the dataset.
