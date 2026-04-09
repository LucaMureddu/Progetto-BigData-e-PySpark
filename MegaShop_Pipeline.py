import os
import glob
import warnings
import pandas as pd
import dask.dataframe as dd
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as _sum
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

# python3 MegaShop_Pipeline.py


# Spegniamo tutti gli avvisi inutili per una migliore leggibilità dei risultati
warnings.filterwarnings("ignore")
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

# ESERCIZIO 1: Ingestion e Limiti di Memoria (Pandas vs Dask)
print("--- ESERCIZIO 1: PANDAS VS DASK ---")

json_path_pattern = "./data_local/json/*.jsonl"

# 1. Il blocco di Pandas
print("\nElaborazione con Pandas in corso...")
total_amount_pd = 0
json_files = glob.glob(json_path_pattern)

for file in json_files:
    df_pd = pd.read_json(file, lines=True)
    total_amount_pd += df_pd['amount'].sum()

print(f"Pandas - Somma totale amount: {total_amount_pd}")

# 2. La soluzione Dask
print("\nElaborazione con Dask in corso...")
ddf = dd.read_json(json_path_pattern)
avg_amount_by_payment = ddf.groupby('payment_type')['amount'].mean().compute()

print("Dask - Media importi per payment_type:")
print(avg_amount_by_payment)

# ESERCIZIO 2: Pipeline ETL con PySpark
print("\n--- ESERCIZIO 2: PIPELINE ETL PYSPARK ---")

# 1. Inizializza una SparkSession.
spark = SparkSession.builder \
    .appName("MegaShop_DataEngineering") \
    .config("spark.sql.legacy.parquet.nanosAsLong", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Extract
print("Estrazione dati Parquet...")
df_transactions = spark.read.parquet("./data_local/parquet/transactions_batch_*.parquet")
df_products = spark.read.parquet("./data_local/parquet/products.parquet")
df_regions = spark.read.parquet("./data_local/parquet/regions.parquet")

# 3. Transform
print("Trasformazione e Join dei dati...")
df_joined = df_transactions.join(df_products, on="product_id", how="left") \
                           .join(df_regions, on="region_id", how="left")

df_final = df_joined.select(
    col("transaction_id"), 
    col("region_name"), 
    col("category"), 
    col("amount"), 
    col("year")
)

# 4. Load
print("Salvataggio dati partizionati in Parquet...")
output_path = "data_local/processed_sales"
df_final.write.partitionBy("year").parquet(output_path, mode="overwrite")
print(f"Dati salvati con successo in {output_path}/")

# ESERCIZIO 3: Data Visualization (Reporting)
print("\n--- ESERCIZIO 3: DATA VISUALIZATION ---")

revenue_by_category_spark = df_final.groupBy("category") \
                                    .agg(_sum("amount").alias("Fatturato_Totale"))

df_revenue_pd = revenue_by_category_spark.toPandas()

# Creazione del grafico con Seaborn
plt.figure(figsize=(10, 6))
sns.barplot(data=df_revenue_pd, x="category", y="Fatturato_Totale", hue="category", palette="viridis", legend=False)

plt.title("Fatturato Totale per Categoria", fontsize=16)
plt.xlabel("Categoria", fontsize=12)
plt.ylabel("Fatturato Totale (€)", fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()

# Salvataggio del grafico
plt.savefig("fatturato_per_categoria.png")
print("Grafico salvato come 'fatturato_per_categoria.png'. Chiusura finestra per continuare...")
plt.show()

# ESERCIZIO 4 (Bonus): Real-Time Streaming
print("\n--- ESERCIZIO 4: REAL-TIME STREAMING ---")

STREAMING_DIR = "data_local/json/"
os.makedirs(STREAMING_DIR, exist_ok=True)

streaming_schema = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("region_id", IntegerType(), True),
    StructField("amount", DoubleType(), True)
])

print(f"In ascolto sulla cartella: {STREAMING_DIR} (Premi CTRL+C per interrompere)")

streaming_df = spark.readStream \
    .schema(streaming_schema) \
    .json(STREAMING_DIR)

transactions_per_region = streaming_df.groupBy("region_id").count()

query = transactions_per_region.writeStream \
    .outputMode("complete") \
    .format("console") \
    .start()

query.awaitTermination()