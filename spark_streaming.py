from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace, from_json, coalesce, lit, concat_ws, when, udf
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.ml import PipelineModel
from pymongo import MongoClient
import nltk
nltk.download('wordnet', download_dir='/tmp/nltk_data')
nltk.download('omw-1.4', download_dir='/tmp/nltk_data')
nltk.data.path.append('/tmp/nltk_data')
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    if not text:
        return ""
    words = text.split()
    return " ".join([lemmatizer.lemmatize(word) for word in words])

spark = SparkSession.builder \
    .appName("AmazonReviewsStreaming") \
    .master("local[2]") \
    .config("spark.driver.memory", "2g") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
lemmatize_udf = spark.udf.register("lemmatize_udf", lemmatize_text, StringType())

model = PipelineModel.load("/models/best_model")
print("✅ Modèle chargé")

schema = StructType([
    StructField("id",         StringType(),  True),
    StructField("product_id", StringType(),  True),
    StructField("user_id",    StringType(),  True),
    StructField("score",      IntegerType(), True),
    StructField("summary",    StringType(),  True),
    StructField("text",       StringType(),  True),
    StructField("time",       StringType(),  True),
    StructField("timestamp",  StringType(),  True),
])

df_raw = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:29092") \
    .option("subscribe", "amazon-reviews") \
    .option("startingOffsets", "earliest") \
    .option("maxOffsetsPerTrigger", "200") \
    .load()

df_parsed = df_raw.select(
    from_json(col("value").cast("string"), schema).alias("data")
).select("data.*")

df_parsed = df_parsed \
    .withColumn("text",    coalesce(col("text"),    lit(""))) \
    .withColumn("summary", coalesce(col("summary"), lit("")))

df_clean = df_parsed \
    .withColumn("combined_text", concat_ws(" ", col("summary"), col("text"))) \
    .withColumn("clean_text", lower(col("combined_text"))) \
    .withColumn("clean_text", regexp_replace(col("clean_text"), "[^a-zA-Z\\s]", "")) \
    .withColumn("clean_text", coalesce(col("clean_text"), lit("")))
df_clean = df_clean.withColumn("clean_text", lemmatize_udf(col("clean_text")))

df_predictions = model.transform(df_clean)

_mongo_client = None

def get_mongo_db():
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = MongoClient("mongodb://mongodb:27017/", serverSelectionTimeoutMS=5000)
    return _mongo_client["amazon_reviews"]

def save_to_mongo(batch_df, batch_id):
    try:
        batch_df = batch_df.filter(col("text").isNotNull() & (col("text") != ""))
        count = batch_df.count()
        if count == 0:
            return
        batch_df = batch_df.withColumn("sentiment",
            when(col("prediction") == 0.0, "Négatif")
            .when(col("prediction") == 1.0, "Neutre")
            .otherwise("Positif")
        )
        records = batch_df.select(
            "id", "product_id", "user_id", "score",
            "text", "summary", "time", "timestamp",
            "prediction", "sentiment"
        ).toPandas().to_dict("records")
        db = get_mongo_db()
        db["streaming_predictions"].insert_many(records)
        print(f"✅ Batch {batch_id} : {count} prédictions sauvegardées")
    except Exception as e:
        print(f"❌ Erreur batch {batch_id}: {e}")

query = df_predictions.writeStream \
    .foreachBatch(save_to_mongo) \
    .outputMode("append") \
    .trigger(processingTime="10 seconds") \
    .option("checkpointLocation", "/tmp/spark_checkpoint") \
    .start()

print("🔥 Spark Streaming démarré — en attente de messages Kafka...")
query.awaitTermination()