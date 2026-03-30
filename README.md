# Big Data Customer Segmentation — EDA & RFM Analysis

> *Large-scale customer behaviour analysis and RFM segmentation on 541,909 e-commerce transactions using PySpark on AWS.*

[![PySpark](https://img.shields.io/badge/PySpark-3.x-orange?logo=apache-spark)](https://spark.apache.org)
[![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20EMR-FF9900?logo=amazonaws)](https://aws.amazon.com)
[![Course](https://img.shields.io/badge/UNT-Intro%20to%20Big%20Data%20%26%20Data%20Science%20Spring%202025-00853E)]()

**Team (Group 5):** Tarun Sadarla · Ramyasri Murugesan · HariPriya · Akash

**Team lead's repository:** [github.com/ramyasri-m/Big_Data_Customer_Segmentation](https://github.com/ramyasri-m/Big_Data_Customer_Segmentation)

---

## Overview

This repository documents **Tarun Sadarla's individual contribution** to the team project — a comprehensive **PySpark EDA and RFM (Recency-Frequency-Monetary) analysis** on the UCI Online Retail dataset, run entirely on **AWS** (S3 + EMR Spark clusters).

The team's full pipeline:

```
OnlineRetail.csv (S3)
    ↓ Preprocessing (HariPriya) → cleaned CSV on S3
    ↓ EDA + RFM Analysis (Tarun) → RFM table on S3   ← THIS REPO
    ↓ Clustering — K-Means + Bisecting K-Means (Ramyasri)
    ↓ Cluster Evaluation + Visualisation (Akash, HariPriya)
```

---

## Dataset

**Source:** [UCI Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail)

| Attribute | Value |
|---|---|
| Records | 541,909 transactions |
| Cleaned records | ~499,000 (after preprocessing) |
| Date range | December 2010 – December 2011 |
| Countries | 38 unique countries |
| Columns | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country |

**AWS Storage:** `s3://project-tarun/Ecommerce_Final_Cleaned.csv`

---

## My Contributions (Data Analyst — Tarun Sadarla)

### 1. Exploratory Data Analysis (60-cell PySpark notebook)

A comprehensive EDA exploring customer behaviour from multiple angles:

#### Customer Geography
- **3,920 unique customers** from the United Kingdom alone — 89% of the entire customer base
- UK generates **£8.9M** (~88%) of total revenue; EIRE (£285K) and Netherlands (£285K) are distant second and third
- Singapore has the **highest average invoice value at £5,627** per invoice despite few customers

#### Product Analysis
- Most frequently purchased: **WHITE HANGING HEART T-LIGHT HOLDER** (2,446 transactions)
- **JUMBO BAG RED RETROSPOT** (2,157) and **REGENCY CAKESTAND 3 TIER** (2,062) follow
- Japan shows the highest quantity standard deviation (183.17) — indicating highly variable bulk orders

#### Revenue Trends
| Month | Revenue | Note |
|-------|---------|------|
| Dec 2010 | £833,106 | Dataset start |
| Feb 2011 | £522,941 | Low point |
| Sep 2011 | £1,019,687 | Q3 surge |
| Nov 2011 | **£1,461,756** | Peak month |
| Dec 2011 | £433,668 | Partial month |

#### Customer Concentration
- Customer **16547 accounts for £1,772,220** — a single customer representing ~18% of all revenue
- The same customer placed **2,189 unique invoices** — by far the most active

### 2. RFM Analysis

Built the full RFM table feeding into the clustering pipeline:

**Recency** — Days since customer's last purchase (relative to dataset max date)

**Frequency** — Count of unique invoice numbers per customer

**Monetary** — Total revenue generated per customer (Quantity × UnitPrice, rounded to 2dp)

The combined RFM DataFrame was saved to `s3://project-tarun/Output/` as CSV for downstream clustering by Ramyasri.

```python
# RFM computation (PySpark)
recency_df  = df.groupBy("CustomerID").agg(max("InvoiceTimestamp")...)
                .withColumn("Recency", datediff(lit(max_date), col("LastPurchaseDate")))
frequency_df = df.groupBy("CustomerID").agg(countDistinct("InvoiceNo").alias("Frequency"))
monetary_df  = df.groupBy("CustomerID").agg(round(sum("Revenue"), 2).alias("Monetary"))
rfm_df = recency_df.join(frequency_df, "CustomerID").join(monetary_df, "CustomerID")
```

---

## AWS Platform

The entire project was executed on AWS as part of the course (Spring 2025, Prof. Dr. Zeenat Tariq):
- **S3** — data storage (raw CSV, cleaned CSV, RFM output)
- **EMR** — Spark cluster execution (Hadoop/YARN)
- **EC2** — underlying compute nodes

---

## Repository Structure

```
big-data-customer-segmentation/
│
├── README.md
├── .gitignore
│
├── notebooks/
│   └── data_analysis_eda_rfm.ipynb   ← Main notebook: 60-cell PySpark EDA + RFM
│
├── src/
│   └── data_analysis.py              ← Same logic as a standalone PySpark script
│
├── architecture/
│   └── aws_architecture.drawio       ← AWS pipeline architecture diagram (draw.io)
│
├── results/
│   ├── analysis_summary.csv          ← Key numbers and findings
│   └── figures/
│       ├── fig_pipeline.png          ← Full team pipeline diagram
│       ├── fig_customers_by_country.png
│       ├── fig_monthly_revenue.png
│       ├── fig_top_customers.png
│       └── fig_revenue_by_country.png
│
└── docs/
    ├── final_presentation.pptx       ← Group 5 final presentation
    └── data_preprocessing_report.pdf ← HariPriya's preprocessing report
```

---

## Key Result Figures

| Figure | Description |
|--------|-------------|
| [`fig_pipeline.png`](results/figures/fig_pipeline.png) | Full team pipeline: preprocessing → EDA/RFM → clustering |
| [`fig_customers_by_country.png`](results/figures/fig_customers_by_country.png) | UK dominates with 3,920 of ~4,400 unique customers |
| [`fig_monthly_revenue.png`](results/figures/fig_monthly_revenue.png) | Monthly revenue trend — Nov 2011 peak at £1.46M |
| [`fig_top_customers.png`](results/figures/fig_top_customers.png) | Top 10 customers; Customer 16547 = £1.77M alone |
| [`fig_revenue_by_country.png`](results/figures/fig_revenue_by_country.png) | Revenue by country — UK ~88% of total |

---

## Running the Code

### On AWS EMR
```bash
spark-submit src/data_analysis.py
```

### Locally (with sample data)
```bash
pip install pyspark
# Update INPUT_PATH in data_analysis.py to point to local CSV
python src/data_analysis.py
```

---

*CSCE — Intro to Big Data and Data Science, University of North Texas, Spring 2025*
*Instructor: Prof. Dr. Zeenat Tariq*
