"""
data_analysis.py
----------------
PySpark EDA and RFM analysis on the Online Retail dataset.
Replicates the analysis from notebooks/data_analysis_eda_rfm.ipynb
as a standalone script.

Dataset: UCI Online Retail (via S3)
    - 541,909 transactions
    - 8 columns: InvoiceNo, StockCode, Description, Quantity,
                 InvoiceDate, UnitPrice, CustomerID, Country
    - Date range: Dec 2010 – Dec 2011

Platform: AWS (S3 + EMR/Spark cluster)
    - Input:  s3://project-tarun/Ecommerce_Final_Cleaned.csv
    - Output: s3://project-tarun/Output/  (RFM table as CSV)

Usage (local):
    python data_analysis.py

Usage (AWS EMR):
    spark-submit data_analysis.py
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import (to_timestamp, coalesce, col, sum as _sum,
                                    avg, max as _max, min as _min, countDistinct,
                                    stddev, count, round as _round, to_date, datediff, lit)


# ── 1. Spark Session ────────────────────────────────────────────────
spark = SparkSession.builder.appName("OnlineRetailEDA").getOrCreate()
spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")


# ── 2. Load Data ─────────────────────────────────────────────────────
INPUT_PATH  = "s3://project-tarun/Ecommerce_Final_Cleaned.csv"
OUTPUT_PATH = "s3://project-tarun/Output/"

# For local testing, replace with: "data/OnlineRetail.csv"
df_raw = spark.read.csv(INPUT_PATH, header=True, inferSchema=True)

# Parse timestamps (two possible date formats in the dataset)
df = df_raw.withColumn(
    "InvoiceTimestamp",
    coalesce(
        to_timestamp("InvoiceDate", "MM/dd/yyyy HH:mm"),
        to_timestamp("InvoiceDate", "MM-dd-yyyy HH:mm:ss")
    )
).drop("InvoiceDate")

# Add Revenue column
df = df.withColumn("Revenue", col("Quantity") * col("UnitPrice"))
# Add Month column
df = df.withColumn("Month", F.date_format("InvoiceTimestamp", "yyyy-MM"))

print(f"Total records: {df.count():,}")
df.printSchema()


# ── 3. EXPLORATORY DATA ANALYSIS ─────────────────────────────────────

print("\n[1] Unique customers per country (top 15):")
df.groupBy("Country") \
  .agg(countDistinct("CustomerID").alias("UniqueCustomers")) \
  .orderBy("UniqueCustomers", ascending=False) \
  .show(15)

print("\n[2] Total quantity sold per country (top 10):")
df.groupBy("Country") \
  .agg(F.sum("Quantity").alias("TotalQuantity")) \
  .orderBy("TotalQuantity", ascending=False) \
  .show(10)

print("\n[3] Total revenue per country (top 10):")
df.groupBy("Country") \
  .agg(F.sum("Revenue").alias("TotalRevenue")) \
  .orderBy("TotalRevenue", ascending=False) \
  .show(10)

print("\n[4] Most frequently purchased items (top 10):")
df.groupBy("Description") \
  .agg(count("*").alias("Frequency")) \
  .orderBy("Frequency", ascending=False) \
  .show(10)

print("\n[5] Top customers by total revenue (top 10):")
df.groupBy("CustomerID") \
  .agg(F.sum("Revenue").alias("TotalRevenue")) \
  .orderBy("TotalRevenue", ascending=False) \
  .show(10)

print("\n[6] Number of invoices per customer (top 10):")
df.groupBy("CustomerID") \
  .agg(countDistinct("InvoiceNo").alias("NumInvoices")) \
  .orderBy("NumInvoices", ascending=False) \
  .show(10)

print("\n[7] Monthly revenue trend:")
df.groupBy("Month") \
  .agg(F.sum("Revenue").alias("MonthlyRevenue")) \
  .orderBy("Month") \
  .show(20)


# ── 4. ADVANCED ANALYSIS ─────────────────────────────────────────────

print("\n[8] Top 10 revenue-generating products per country:")
df.groupBy("Country", "Description") \
  .agg(F.sum("Revenue").alias("TotalRevenue")) \
  .orderBy("Country", F.desc("TotalRevenue")) \
  .show(10, truncate=False)

print("\n[9] Monthly revenue per country (top 20):")
df.groupBy("Month", "Country") \
  .agg(F.sum("Revenue").alias("MonthlyRevenue")) \
  .orderBy("Month", "Country") \
  .show(20, truncate=False)

print("\n[10] Customer repeat purchase frequency per product (top 10):")
df.groupBy("CustomerID", "Description") \
  .agg(countDistinct("InvoiceNo").alias("TimesPurchased")) \
  .orderBy(F.desc("TimesPurchased")) \
  .show(10, truncate=False)


# ── 5. STATISTICAL ANALYSIS ──────────────────────────────────────────

print("\n[11] Average revenue per invoice per country (top 10):")
df.groupBy("Country", "InvoiceNo") \
  .agg(F.sum("Revenue").alias("InvoiceRevenue")) \
  .groupBy("Country") \
  .agg(avg("InvoiceRevenue").alias("AvgInvoiceRevenue")) \
  .orderBy("AvgInvoiceRevenue", ascending=False) \
  .show(10)

print("\n[12] Std deviation of product quantity per country (top 10):")
df.groupBy("Country") \
  .agg(stddev("Quantity").alias("QuantityStdDev")) \
  .orderBy(F.desc("QuantityStdDev")) \
  .show(10)

print("\n[13] Customer purchase behaviour (avg revenue, avg qty, total invoices):")
df.groupBy("CustomerID") \
  .agg(
      avg("Revenue").alias("AvgRevenue"),
      avg("Quantity").alias("AvgQuantity"),
      countDistinct("InvoiceNo").alias("TotalInvoices")
  ) \
  .orderBy(F.desc("AvgRevenue")) \
  .show(10)

print("\n[14] Average monthly revenue growth per country (top 10):")
df.groupBy("Country", "Month") \
  .agg(F.sum("Revenue").alias("MonthlyRevenue")) \
  .groupBy("Country") \
  .agg(avg("MonthlyRevenue").alias("AvgMonthlyRevenue")) \
  .orderBy(F.desc("AvgMonthlyRevenue")) \
  .show(10)


# ── 6. RFM ANALYSIS ──────────────────────────────────────────────────

df = df.withColumn("InvoiceTimestamp", to_date("InvoiceTimestamp"))
max_date = df.agg(_max("InvoiceTimestamp")).collect()[0][0]

# Recency: days since last purchase (from dataset max date)
recency_df = df.groupBy("CustomerID") \
    .agg(_max("InvoiceTimestamp").alias("LastPurchaseDate")) \
    .withColumn("Recency", datediff(lit(max_date), col("LastPurchaseDate"))) \
    .drop("LastPurchaseDate")

# Frequency: number of unique invoices
frequency_df = df.select("CustomerID", "InvoiceNo").dropDuplicates() \
    .groupBy("CustomerID") \
    .agg(countDistinct("InvoiceNo").alias("Frequency"))

# Monetary: total revenue
monetary_df = df.withColumn("Revenue", col("Quantity") * col("UnitPrice")) \
    .groupBy("CustomerID") \
    .agg(_round(_sum("Revenue"), 2).alias("Monetary"))

# Combine into RFM table
rfm_df = recency_df.join(frequency_df, "CustomerID") \
                   .join(monetary_df, "CustomerID")

print("\n[RFM Table] Sample:")
rfm_df.show(20)
print(f"Total customers in RFM table: {rfm_df.count():,}")

# Save RFM table to S3
rfm_df.write \
    .option("header", "true") \
    .mode("overwrite") \
    .csv(OUTPUT_PATH)

print(f"\nRFM table saved to: {OUTPUT_PATH}")
spark.stop()
