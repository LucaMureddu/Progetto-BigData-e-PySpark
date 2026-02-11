import pandas as pd
import numpy as np
import dask.dataframe as dd
import os
import time
import shutil
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, rand, from_json
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, TimestampType
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from delta import configure_spark_with_delta_pip

# Definiamo i percorsi per simulare un Data Lake locale
BASE_DIR = "data_lake_simulato"
RAW_DIR = os.path.join(BASE_DIR, "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")

# Pulizia iniziale
if os.path.exists(BASE_DIR):
    shutil.rmtree(BASE_DIR)
os.makedirs(RAW_DIR)
os.makedirs(PROCESSED_DIR)

# Parte 0: Creazione dek Dataset di esempio

N_RIGHE = 2_000_000  # Generiamo 2 milioni di righe per simulare un dataset di grandi dimensioni

data = {
    'TransactionID': np.arange(1, N_RIGHE + 1),
    'Date': pd.date_range(start='2020-01-01', periods=N_RIGHE, freq='s'), 
    'ProductID': np.random.randint(1, 1000, N_RIGHE),
    'CategoryID': np.random.randint(1, 20, N_RIGHE),
    'Region': np.random.choice(['North', 'South', 'East', 'West', 'Central'], N_RIGHE),
    'SalesAmount': np.round(np.random.uniform(10, 500, N_RIGHE), 2),
    'Description': np.random.choice(['Order verified', 'Refund requested', 'Standard transaction', 'Promo applied'], N_RIGHE)
}

df_pandas_gen = pd.DataFrame(data)

df_pandas_gen.loc[0:10000, 'SalesAmount'] = np.nan  # Introduciamo alcuni valori NaN per testare la pulizia dei dati

csv_path = os.path.join(RAW_DIR, "sales_data.csv")
df_pandas_gen.to_csv(csv_path, index=False)

# Creiamo un secondo piccolo dataset per simulare una tabella dimensionale (es. Nomi Categorie)
print("Generazione file Categorie per testare il Merge...")
categorie_data = {
    'CategoryID': np.arange(1, 21), 
    'CategoryName': [f'Cat_Special_{i}' for i in range(1, 21)]
}

df_cat = pd.DataFrame(categorie_data)
cat_path = os.path.join(RAW_DIR, "categories.csv")
df_cat.to_csv(cat_path, index=False)
print(f"File categorie salvato in: {cat_path}")

del df_pandas_gen  # Libera memoria

file_size_mb = os.path.getsize(csv_path) / (1024 * 1024)

print(f"Dataset salvato in {csv_path} ({file_size_mb:.2f} MB)")

# Parte 1 – Limiti di Pandas e introduzione a Dask

# 1. Analizzare i limiti di Pandas nella gestione di dataset di grandi dimensioni.

print("Test Performance Pandas (Caricamento in RAM)")

start_pd = time.time()

df_pd = pd.read_csv(csv_path)

# esempio di operazione: calcolo medio delle vendite per regione

mean_sales_pd = df_pd.groupby('Region')['SalesAmount'].mean()

end_pd = time.time()

print(f"Pandas - Tempo di caricamento e calcolo: {end_pd - start_pd:.2f} secondi")
print("Risultato Pandas (Preview):\n", mean_sales_pd.head(2))

# Pulizia Ram 

del df_pd

# 2. Applicare tecniche di ottimizzazione (chunking, tipi di dato efficienti).

print("Ottimizzazione Pandas con Chunking")

start_chunk = time.time()

chunk_size = 500_000
total_sum = 0
total_count = 0

for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
    chunk_sum = chunk.groupby('Region')['SalesAmount'].sum()
    chunk_count = chunk.groupby('Region')['SalesAmount'].count()

    total_sum += chunk_sum if isinstance(total_sum, int) else total_sum.add(chunk_sum, fill_value=0)
    total_count += chunk_count if isinstance(total_count, int) else total_count.add(chunk_count, fill_value=0)

mean_sales_chunk = total_sum / total_count

end_chunk = time.time()

print(f"Pandas con Chunking - Tempo: {end_chunk - start_chunk:.2f} secondi")
print("Risultato Chunking (Preview):\n", mean_sales_chunk.head(2))

# 3. Introdurre Dask e parallelizzare le operazioni su DataFrame.

print("Test Performance Dask DataFrame")

start_dask = time.time()

# Parte 2 – Dask DataFrame e calcolo distribuito

# 4. Creare Dask DataFrame e confrontarli con Pandas.

ddf = dd.read_csv(csv_path)

grouped_dask = ddf.groupby('Region')['SalesAmount'].mean()

result_dask = grouped_dask.compute()

end_dask = time.time()

print(f"Dask - Tempo di caricamento e calcolo: {end_dask - start_dask:.2f} secondi")
print("Risultato Dask (Preview):\n", result_dask.head(2))

# 5. Utilizzare diversi schedulers e monitorare le performance.

import dask.config

print("Test Scheduler: 'threads'")

start_threads = time.time()

res_threads = ddf.groupby('Region')['SalesAmount'].mean().compute()

print(f"Tempo Scheduler Threads: {time.time() - start_threads:.2f} secondi")

print("Test Scheduler: 'processes'")

with dask.config.set(scheduler='processes'):
    start_proc = time.time()
    res_proc = ddf.groupby('Region')['SalesAmount'].mean().compute()
    print(f"Tempo Scheduler Processes: {time.time() - start_proc:.2f} secondi")

# 6. Applicare operazioni distribuite (groupby, merge, join).

ddf_cat = dd.read_csv(cat_path)

ddf_merged = ddf.merge(ddf_cat, on='CategoryID', how='left')

start_merge = time.time()
top_categories = ddf_merged.groupby('CategoryName')['SalesAmount'].sum().compute().sort_values(ascending=False).head(5)

end_merge = time.time()

print(f"Dask Merge - Tempo: {end_merge - start_merge:.2f} secondi")
print("Top 5 Categorie per Vendite:\n", top_categories)

# Parte 3 – Architetture Big Data e storage distribuito

# 7. Gestire formati Parquet e ORC per ottimizzare spazio e accesso.
# 8. Configurare storage distribuito (S3/HDFS).(Simulato localmente)

parquet_path = os.path.join(PROCESSED_DIR, "sales_data.parquet")

start_etl = time.time()

# 9. Applicare principi di ETL scalabile e pipeline distribuite

# Eseguiamo una Pipeline ETL semplice: EXTRACT (Leggi CSV) -> TRANSFORM (Già fatto con Dask) -> LOAD (Scrivi Parquet)

ddf.to_parquet(parquet_path, engine ='pyarrow')

end_etl = time.time()

print(f"ETL Dask Parquet - Tempo: {end_etl - start_etl:.2f} secondi")

# Calcoliamo la dimensione del dataset Parquet

parquet_size_mb = sum(os.path.getsize(os.path.join(parquet_path, f)) for f in os.listdir(parquet_path) if f.endswith('.parquet')) / (1024 * 1024)

print(f"Dimensione file originale CSV: {file_size_mb:.2f} MB")
print(f"Dimensione file Parquet (compresso): {parquet_size_mb:.2f} MB")

print("Spazio risparmiato con Parquet (MB): ", file_size_mb - parquet_size_mb, "MB")

# Parte 4 – Introduzione a PySpark e Spark DataFrame

# 10. Descrivere l’architettura di Spark e differenze rispetto a Pandas.
# Spark lavora in cluster: Driver coordina, Executors (nei nodi) calcolano.
# Differenza 1: Scaling. Pandas è single-node (limitato dalla RAM del pc), Spark è distribuito (scala orizzontalmente).
# Differenza 2: Lazy Evaluation. Pandas esegue subito ogni riga. Spark costruisce un piano (DAG) ed esegue solo quando chiamo un'azione (es. show() o count()).

print("\n AVVIO SESSIONE SPARK (Configurazione Delta Lake)")

builder = SparkSession.builder \
    .appName("ProgettoFinale_BigData_PySpark") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "4g") \
    
spark = configure_spark_with_delta_pip(builder).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("Sessione Spark avviata.")

# 11. Caricare dataset in Spark DataFrame e confrontarne le performance.

start_spark = time.time()

df_spark = spark.read.parquet(parquet_path)

# 12. Applicare transformations e actions per analisi distribuita.

grouped_spark = df_spark.groupBy('Region').avg('SalesAmount')
grouped_spark.show()

end_spark = time.time()

print(f"Spark - Tempo di caricamento e calcolo: {end_spark - start_spark:.2f} secondi")

# Parte 5 – Spark SQL e pipeline aziendali

# 13. Creare query distribuite con Spark SQL.

df_spark.createOrReplaceTempView("vendite")

query_sql = """
    SELECT Region, AVG(SalesAmount) as Media_Vendite, COUNT(*) as Num_Ordini
    FROM vendite
    GROUP BY Region
    ORDER BY Media_Vendite DESC
"""

print("Esecuzione query SQL Distribuita...")
spark.sql(query_sql).show()

# 14. Integrare PySpark con database aziendali e file system distribuiti (Teorico/Simulato qui).
# 15. Costruire pipeline ETL scalabili (L'abbiamo fatto sopra con Dask -> Parquet -> Spark).

# Parte 6 – Performance tuning e ML distribuito

# 16. Ottimizzare PySpark con partitioning, caching e shuffles.

df_spark.cache()

df_optimized = df_spark.repartition(4)

print("DataFrame Spark ottimizzato con caching e repartitioning.")

# 17. Creare pipeline di machine learning distribuite con MLlib.

# Feature Engineering: Creo colonne numeriche fittizie per l'esempio

df_ml = df_optimized.withColumn("Quantity", (rand() * 10).cast("int")) \
                    .withColumn("Discount", (rand() * 0.3)) \
                    .na.drop() # Rimuove eventuali null rimasti per il ML

assembler = VectorAssembler(
    inputCols=["Quantity", "Discount"], 
    outputCol="features"
)

df_transformed = assembler.transform(df_ml)

# Split Training/Test

train_data, test_data = df_transformed.randomSplit([0.8, 0.2], seed=42)

# Training del modello

print("Training modello Linear Regression...")
lr = LinearRegression(featuresCol='features', labelCol='SalesAmount')
lr_model = lr.fit(train_data)


# 18. Valutare i modelli e integrare con MLflow.

predictions = lr_model.transform(test_data)
evaluator = RegressionEvaluator(
    labelCol="SalesAmount", predictionCol="prediction", metricName="rmse"
)
rmse = evaluator.evaluate(predictions)

print(f"Root Mean Squared Error (RMSE) sul test data = {rmse:.2f}")
# Nota: In produzione, questo valore verrebbe loggato su MLflow.

# Parte 7 – Streaming e Data Lake

# 19. Implementare Spark Structured Streaming per flussi real-time.
# 20. Gestire JSON e Avro semi-strutturati.
# 21. Integrare PySpark con Delta Lake e cloud storage (S3, GCS, Azure).

# Simuliamo l'arrivo di dati JSON in tempo reale in una cartella
STREAM_INPUT_DIR = os.path.join(BASE_DIR, "streaming_in")
os.makedirs(STREAM_INPUT_DIR, exist_ok=True)

# Definiamo lo schema per i dati in arrivo (JSON)
json_schema = StructType([
    StructField("TransactionID", IntegerType(), True),
    StructField("Region", StringType(), True),
    StructField("SalesAmount", DoubleType(), True)
])

# Creiamo un file JSON "in arrivo"
json_data = """
{"TransactionID": 9991, "Region": "North", "SalesAmount": 150.0}
{"TransactionID": 9992, "Region": "West", "SalesAmount": 200.5}
"""
with open(os.path.join(STREAM_INPUT_DIR, "new_sales.json"), "w") as f:
    f.write(json_data)

# Lettura Stream: Spark "osserva" la cartella in attesa di file
df_stream = spark.readStream \
    .schema(json_schema) \
    .json(STREAM_INPUT_DIR)

# Scrittura Stream su Delta Lake (Checkpointing necessario per fault-tolerance)
# Usiamo trigger(once=True) per eseguire il batch una volta sola e non bloccare lo script
print("Elaborazione Stream verso Delta Lake...")
query_stream = df_stream.writeStream \
    .format("delta") \
    .outputMode("append") \
    .option("checkpointLocation", os.path.join(BASE_DIR, "checkpoints")) \
    .option("path", os.path.join(PROCESSED_DIR, "delta_sales_table")) \
    .trigger(once=True) \
    .start()

query_stream.awaitTermination()
print("Streaming batch completato e salvato in formato Delta.")

# Parte 8 – Debugging, monitoraggio e insight

# 22. Monitorare pipeline PySpark con Spark UI e log distribuiti.

print(f"Spark UI è accessibile (mentre lo script gira) a: {spark.sparkContext.uiWebUrl}")

# 23. Effettuare debugging di job falliti o lenti.

# Simulazione Debugging (Gestione errori)
print("Simulazione Debugging pipeline...")
try:
    # Proviamo a leggere un file che non esiste per generare un errore controllato
    spark.read.parquet("percorso/inesistente").show()
except Exception as e:
    print("DEBUG: Errore catturato correttamente (File non trovato). Il job continua.")

# 24. Produrre visualizzazioni e insight aziendali (es. vendite per area, trend di crescita.)

print("\n INSIGHT AZIENDALE FINALE (Lettura dal Data Lake aggiornato)")

# Leggiamo la tabella Delta dove sono finiti anche i dati dello streaming

df_final_delta = spark.read.format("delta").load(os.path.join(PROCESSED_DIR, "delta_sales_table"))

df_final_delta.createOrReplaceTempView("vendite_aggiornate")

insight_df = spark.sql("""
    SELECT 
        Region, 
        ROUND(SUM(SalesAmount), 2) as Totale_Vendite,
        COUNT(*) as Numero_Transazioni,
        CASE 
            WHEN SUM(SalesAmount) > 100000 THEN 'Top Performer'
            ELSE 'Standard'
        END as Status
    FROM vendite_aggiornate 
    GROUP BY Region
    ORDER BY Totale_Vendite DESC
""")

insight_df.show()

print("Verifica presenza dati streaming nel Data Lake:")
spark.sql("SELECT * FROM vendite_aggiornate WHERE TransactionID > 9990").show()

# CHIUSURA DEFINITIVA
spark.stop()

print("PROGETTO COMPLETATO")