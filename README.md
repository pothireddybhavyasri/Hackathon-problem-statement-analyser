<p align="center">
  <img src="./public/readme/animated-hero.svg" alt="Hackathon Insights — Problem Statement Analytics and Machine Learning Platform. Clean datasets. Model trends. Surface insights." width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-007BA7?style=flat-square&labelColor=050505&logo=python&logoColor=F8FAFC">
  <a href="https://hackathon-insights.streamlit.app/"><img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-Multi-Page-FF2D75?style=flat-square&labelColor=050505&logo=streamlit&logoColor=F8FAFC"></a>
  <img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn-00A6D6?style=flat-square&labelColor=050505&logo=scikitlearn&logoColor=F8FAFC">
  <img alt="SQLite" src="https://img.shields.io/badge/Database-SQLite-8B5CF6?style=flat-square&labelColor=050505&logo=sqlite&logoColor=F8FAFC">
</p>

<h3 align="center">A Python, Streamlit, and scikit-learn analytics platform transforming raw hackathon problem statements into interactive insights.</h3>

<p align="center">
  <a href="https://hackathon-insights.streamlit.app/"><b>https://hackathon-insights.streamlit.app/</b></a>
</p>

<p align="center">
  <a href="#-the-problem">The problem</a> ·
  <a href="#-the-solution">The solution</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-data-analytics-ml-pipeline">Data Analytics & ML Pipeline</a> ·
  <a href="#-workflow">Workflow</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-local-setup--usage">Setup</a> ·
  <a href="https://hackathon-insights.streamlit.app/">Live App</a>
</p>

---

## ◆ The problem

Hackathon problem statements span dozens of domains, technology stacks, and themes, but raw spreadsheets make it hard to spot recurring patterns, domain shifts, or related challenges.

The challenge is not storing problem statements. It is systematically answering:

**Which technologies dominate? How do themes cluster? What trends forecast future tracks?**

---

## ◆ The solution

Hackathon Insights connects automated data cleaning, SQLite persistence, statistical testing, and machine learning inside a 9-page Streamlit dashboard:

- Automated data loading, validation, deduplication, and cleaning (`data_loader.py`, `data_cleaning.py`, `data_validation.py`)
- SQLite analytical storage (`data/hackathon_insights.db`) alongside raw and cleaned CSV datasets
- Exploratory Data Analysis & technology frequency extraction (`eda.py`, `visualizations.py`)
- Statistical hypothesis testing (`statistics_analysis.py` via SciPy & statsmodels)
- Supervised classification & regression models (`classification_models.py`, `regression_models.py`)
- Unsupervised clustering (`clustering.py`), TF-IDF text similarity (`text_similarity.py`), and time-series forecasting (`time_series_analysis.py`)

```text
Raw Dataset (hackathon_problem_statements.csv)
       ↓
Data Validation & Cleaning
       ↓
SQLite Store (hackathon_insights.db)
       ↓
EDA & Statistical Analysis
       ↓
Classification, Regression & Clustering
       ↓
Text Similarity & Forecasting
       ↓
9-Page Streamlit Dashboard
```

Every analytical module under `src/` feeds directly into interactive Plotly, Matplotlib, and Seaborn visualizations across 9 dedicated pages.

---

## ◆ How it works

<p align="center">
  <b>Ingest → Validate → Clean → Explore → Test → Model → Visualize</b>
</p>

<table>
<tr>
<td width="33%" valign="top">

**Data Quality & Cleaning**

Detects missing values, duplicates, and schema anomalies while saving cleaned records and an audit trail.

</td>
<td width="33%" valign="top">

**Exploratory Analysis**

Extracts domain distributions and technology keyword frequencies across problem statements.

</td>
<td width="33%" valign="top">

**Statistical Testing**

Applies hypothesis tests and distributional statistics using SciPy and statsmodels.

</td>
</tr>
<tr>
<td valign="top">

**Machine Learning Lab**

Trains and compares classification, regression, and clustering models with scikit-learn.

</td>
<td valign="top">

**Text Similarity Search**

Matches related hackathon problem statements using NLP vectorization and similarity scoring.

</td>
<td valign="top">

**Trends & Forecasting**

Analyzes temporal patterns and forecasts emerging domains inside `Trends_and_Forecasting`.

</td>
</tr>
</table>

---

## ◆ Data Analytics & ML Pipeline

The modular `src/` analytics package separates ingestion, modeling, and rendering cleanly across 12 specialized Python modules:

- `src/data_cleaning.py` & `src/data_validation.py` enforce schema quality before modeling.
- `src/classification_models.py`, `src/regression_models.py`, and `src/clustering.py` power interactive ML experiments.
- `src/text_similarity.py` & `src/time_series_analysis.py` deliver discovery and forecasting.
- `scripts/run_tests.py` + `pytest` validate pipeline behavior alongside academic docs in `docs/`.

```text
app.py (Executive Overview)
  ├── src/data_loader.py -> src/data_cleaning.py -> src/database.py (SQLite)
  ├── src/eda.py + src/statistics_analysis.py
  ├── src/classification_models.py + src/regression_models.py + src/clustering.py
  └── src/text_similarity.py + src/time_series_analysis.py -> src/visualizations.py
```

<table>
<tr>
<td width="50%" valign="top"><img src="./public/readme/feature-illustrations/analytics-pipeline.svg" alt="Cleaning & SQLite Pipeline" width="100%"></td>
<td width="50%" valign="top"><img src="./public/readme/feature-illustrations/ml-discovery.svg" alt="Modeling & Similarity Lab" width="100%"></td>
</tr>
</table>

---

## ◆ Workflow

<p align="center">
  <img src="./public/readme/workflow.svg" alt="Hackathon Insights Workflow" width="100%">
</p>

Auto-initialized SQLite storage and cached cleaned datasets ensure every page in the Streamlit app stays consistent and responsive.

---

## ◆ Why Hackathon Insights

Static notebooks bury analytical findings inside code cells that non-technical stakeholders cannot explore.

Hackathon Insights packages the entire analytics lifecycle—from raw data cleaning to ML experimentation and SQL methodology—into a live interactive web app.

**One dataset. Twelve analytical modules. Nine interactive dashboards.**

---

## ◆ Product

### Executive Overview & Explorer (`app.py`, `pages/0..3`)

Covers the Analytics Lab, interactive Data Explorer, Data Quality & Cleaning audit, and Exploratory Analysis.

### ML, Similarity & Forecasting (`pages/4..6`)

Interactive Machine Learning Lab, Text Similarity Discovery, and Trends & Forecasting.

### Academic & SQL Transparency (`pages/7..8`, `docs/`)

Maps CS513PE syllabus concepts, SQL queries, data dictionary, and project report.

---

## ◆ Technology

| Layer | Technology |
| --- | --- |
| Web App | Streamlit (`>=1.35.0`), Multi-Page Navigation |
| Data & Numerics | Pandas (`>=2.2.0`), NumPy (`>=1.26.0`), SQLite |
| Statistics & Time Series | SciPy (`>=1.12.0`), Statsmodels (`>=0.14.0`) |
| Machine Learning & NLP | scikit-learn (`>=1.4.0`) |
| Visualization | Plotly (`>=5.20.0`), Matplotlib, Seaborn |
| Testing & Docs | Pytest (`>=8.0.0`), `scripts/run_tests.py`, `docs/` |

---

## ◆ Architecture

<p align="center">
  <img src="./public/readme/architecture.svg" alt="Hackathon Insights System Architecture" width="100%">
</p>

- `app.py` automatically initializes `data/hackathon_insights.db` on startup if not yet present.
- Deployed publicly on Streamlit Community Cloud at `https://hackathon-insights.streamlit.app/`.

---

## ◆ Local Setup & Usage

```bash
git clone https://github.com/pothireddybhavyasri/Hackathon-problem-statement-analyser.git
cd Hackathon-problem-statement-analyser
pip install -r requirements.txt
pytest
streamlit run app.py
```

---

## ◆ Live product

[**https://hackathon-insights.streamlit.app/**](https://hackathon-insights.streamlit.app/)

## ◆ Source

[**https://github.com/pothireddybhavyasri/Hackathon-problem-statement-analyser**](https://github.com/pothireddybhavyasri/Hackathon-problem-statement-analyser)

---

## ◆ Built with purpose

> **Raw problem statements become actionable intelligence only when cleaning, statistical rigor, and interactive exploration work together.**

**One pipeline. Twelve modules. Nine analytical views.**
