from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lower, regexp_replace, concat_ws, coalesce, lit
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import (
    LogisticRegression,
    NaiveBayes,
    LinearSVC,
    OneVsRest,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from datetime import datetime
from pymongo import MongoClient
import os
import nltk
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
nltk.download('omw-1.4')




# ── Initialisation Spark ──────────────────────────────────────────────────────
# local[2] au lieu de local[*] → plus stable sur 8GB RAM
spark = SparkSession.builder \
    .appName("AmazonReviewsTraining") \
    .master("local[2]") \
    .config("spark.executor.memory", "2g") \
    .config("spark.driver.memory", "3g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("✅ Spark démarré")


lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    if not text:
        return ""
    words = text.split()
    return " ".join([lemmatizer.lemmatize(word) for word in words])

from pyspark.sql.functions import udf
from pyspark.sql.types import StringType
lemmatize_udf = spark.udf.register("lemmatize_udf", lemmatize_text, StringType())
# ── Chargement des données ────────────────────────────────────────────────────
df = spark.read.csv("/data/Reviews.csv", header=True, inferSchema=True)
df = df.select("Id", "ProductId", "UserId", "Score", "Summary", "Text", "Time")
df = df.dropna(subset=["Score", "Text"])
df = df.dropDuplicates(["Text"])
print(f"✅ Données chargées : {df.count()} lignes")

# ── Création de la cible (Label) ──────────────────────────────────────────────
# 0 = Négatif (Score < 3), 1 = Neutre (Score = 3), 2 = Positif (Score > 3)
df = df.withColumn("label",
    when(col("Score") < 3, 0.0)
    .when(col("Score") == 3, 1.0)
    .otherwise(2.0)
)

# ── AMÉLIORATION 1 : Combiner Text + Summary ─────────────────────────────────
# Le Summary contient souvent l'essentiel du sentiment ("Terrible!", "Love it!")
# Fusionner les deux double le signal textuel disponible
df = df.withColumn("Summary", coalesce(col("Summary"), lit("")))
df = df.withColumn("combined_text", concat_ws(" ", col("Summary"), col("Text")))

# ── Nettoyage texte ───────────────────────────────────────────────────────────
# ✅ CORRECT
df = df.withColumn("clean_text", lower(col("combined_text")))
df = df.withColumn("clean_text", regexp_replace(col("clean_text"), "[^a-zA-Z\\s]", ""))
df = df.withColumn("clean_text", lemmatize_udf(col("clean_text")))
# ── Partitionnement ───────────────────────────────────────────────────────────
train_df, val_df, test_df = df.randomSplit([0.8, 0.1, 0.1], seed=42)
# Cache en mémoire → évite de recalculer à chaque modèle (gros gain de temps)
train_df.cache()
val_df.cache()
test_df.cache()
print(f"Train: {train_df.count()} | Val: {val_df.count()} | Test: {test_df.count()}")

# ── AMÉLIORATION 2 : Pipeline TF-IDF amélioré ────────────────────────────────
# numFeatures 5000 → 20000 : capture beaucoup plus de vocabulaire utile
# minDocFreq=2 sur IDF : filtre les mots très rares (bruit, fautes de frappe)
# minTokenLength=2 : ignore les lettres isolées (ex: "a", "i")
tokenizer = RegexTokenizer(inputCol="clean_text", outputCol="words", pattern="\\W", minTokenLength=2)
stopwords  = StopWordsRemover(inputCol="words", outputCol="filtered")
hashingTF  = HashingTF(inputCol="filtered", outputCol="raw_features", numFeatures=20000)
idf        = IDF(inputCol="raw_features", outputCol="features", minDocFreq=2)

# ── Évaluateurs ───────────────────────────────────────────────────────────────
eval_accuracy  = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
eval_f1        = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
eval_precision = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
eval_recall    = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

# ── AMÉLIORATION 3 : Modèles optimisés ───────────────────────────────────────
# RandomForest retiré : très lent sur 8GB et moins bon que LR sur données texte
# LR : maxIter=100 (convergence complète) + regParam réduit à 0.001
models_config = {
    "LogisticRegression": LogisticRegression(
        maxIter=100,
        regParam=0.001,
        elasticNetParam=0.0,
        family="multinomial"
    ),
    "NaiveBayes": NaiveBayes(
        smoothing=1.0,
        modelType="multinomial"
    ),
    "SVM_OneVsRest": OneVsRest(
        classifier=LinearSVC(maxIter=50, regParam=0.001)
    ),
}

# ── Entraînement + évaluation ─────────────────────────────────────────────────
results        = []
best_model     = None
best_f1        = 0.0
best_name      = ""
trained_models = {}

print("\n" + "="*60)
print("🔬 COMPARAISON DES MODÈLES")
print("="*60)

for name, classifier in models_config.items():
    print(f"\n⏳ Entraînement : {name}...")
    pipeline = Pipeline(stages=[tokenizer, stopwords, hashingTF, idf, classifier])

    try:
        trained    = pipeline.fit(train_df)
        val_preds  = trained.transform(val_df)
        test_preds = trained.transform(test_df)

        accuracy  = eval_accuracy.evaluate(test_preds)
        f1        = eval_f1.evaluate(test_preds)
        precision = eval_precision.evaluate(test_preds)
        recall    = eval_recall.evaluate(test_preds)

        val_accuracy = eval_accuracy.evaluate(val_preds)
        val_f1       = eval_f1.evaluate(val_preds)

        result = {
            "model":          name,
            "val_accuracy":   round(val_accuracy, 4),
            "val_f1":         round(val_f1, 4),
            "test_accuracy":  round(accuracy, 4),
            "test_f1":        round(f1, 4),
            "test_precision": round(precision, 4),
            "test_recall":    round(recall, 4),
            "trained_at":     datetime.now().isoformat()
        }
        results.append(result)
        trained_models[name] = trained

        print(f"  ✅ Accuracy : {accuracy:.4f} | F1 : {f1:.4f} | Precision : {precision:.4f} | Recall : {recall:.4f}")
        print(f"     Val Accuracy : {val_accuracy:.4f} | Val F1 : {val_f1:.4f}")

        if f1 > best_f1:
            best_f1    = f1
            best_model = trained
            best_name  = name

    except Exception as e:
        print(f"  ❌ Erreur avec {name} : {e}")

# ── Résumé comparatif ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("📊 TABLEAU RÉCAPITULATIF")
print("="*60)
print(f"{'Modèle':<25} {'Accuracy':>10} {'F1':>10} {'Precision':>10} {'Recall':>10}")
print("-"*60)
for r in sorted(results, key=lambda x: x["test_f1"], reverse=True):
    marker = " 🏆" if r["model"] == best_name else ""
    print(f"{r['model']:<25} {r['test_accuracy']:>10.4f} {r['test_f1']:>10.4f} {r['test_precision']:>10.4f} {r['test_recall']:>10.4f}{marker}")

print(f"\n🏆 Meilleur modèle avant optimisation : {best_name} (F1={best_f1:.4f})")

# ── AMÉLIORATION 4 : Grid Search ciblée sur LogisticRegression ───────────────
# On focus uniquement sur LR (le meilleur modèle connu) avec une grid légère
# numFolds=2 au lieu de 3 → 2x moins de calculs → adapté à 8GB RAM
print(f"\n⚙️  Grid Search sur LogisticRegression (modèle le plus prometteur)...")

lr_opt      = LogisticRegression(family="multinomial")
pipeline_cv = Pipeline(stages=[tokenizer, stopwords, hashingTF, idf, lr_opt])

param_grid = ParamGridBuilder() \
    .addGrid(lr_opt.regParam,        [0.0001, 0.001, 0.005]) \
    .addGrid(lr_opt.maxIter,         [100, 200]) \
    .addGrid(lr_opt.elasticNetParam, [0.0, 0.1]) \
    .build()

cv = CrossValidator(
    estimator=pipeline_cv,
    estimatorParamMaps=param_grid,
    evaluator=eval_f1,
    numFolds=2,
    seed=42,
    parallelism=1    # important sur 8GB : évite les OOM
)

cv_model        = cv.fit(train_df)
optimized_preds = cv_model.transform(test_df)

opt_accuracy  = eval_accuracy.evaluate(optimized_preds)
opt_f1        = eval_f1.evaluate(optimized_preds)
opt_precision = eval_precision.evaluate(optimized_preds)
opt_recall    = eval_recall.evaluate(optimized_preds)

print(f"  ✅ Après Grid Search → Accuracy: {opt_accuracy:.4f} | F1: {opt_f1:.4f}")

if opt_f1 > best_f1:
    best_model = cv_model.bestModel
    best_f1    = opt_f1
    best_name  = "LogisticRegression_Optimized"
    print(f"  🎯 Modèle optimisé retenu ! F1 amélioré → {best_f1:.4f}")
    results.append({
        "model":          "LogisticRegression_Optimized",
        "val_accuracy":   None,
        "val_f1":         None,
        "test_accuracy":  round(opt_accuracy, 4),
        "test_f1":        round(opt_f1, 4),
        "test_precision": round(opt_precision, 4),
        "test_recall":    round(opt_recall, 4),
        "trained_at":     datetime.now().isoformat()
    })
else:
    print(f"  ℹ️  Modèle original conservé (pas d'amélioration significative)")

# ── Tableau final complet ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("📊 TABLEAU FINAL (avec optimisation)")
print("="*60)
print(f"{'Modèle':<30} {'Accuracy':>10} {'F1':>10} {'Precision':>10} {'Recall':>10}")
print("-"*65)
for r in sorted(results, key=lambda x: x["test_f1"], reverse=True):
    marker = " 🏆" if r["model"] == best_name else ""
    print(f"{r['model']:<30} {r['test_accuracy']:>10.4f} {r['test_f1']:>10.4f} {r['test_precision']:>10.4f} {r['test_recall']:>10.4f}{marker}")

print(f"\n🏆 Meilleur modèle final : {best_name} (F1={best_f1:.4f})")

# ── Sauvegarde du meilleur modèle ─────────────────────────────────────────────
os.makedirs("/models/best_model", exist_ok=True)
best_model.write().overwrite().save("/models/best_model")
print(f"\n✅ Meilleur modèle sauvegardé dans /models/best_model")

# ── Sauvegarde dans MongoDB ───────────────────────────────────────────────────
client = MongoClient("mongodb://mongodb:27017/")
db     = client["amazon_reviews"]

db["model_comparison"].drop()
db["model_comparison"].insert_many(results)
print("✅ Comparaison des modèles sauvegardée dans MongoDB")

test_preds_final = best_model.transform(test_df)
test_pandas = test_preds_final.select(
    "Id", "ProductId", "UserId", "Score",
    "Text", "Summary", "Time", "label", "prediction"
).toPandas()

test_pandas["sentiment"] = test_pandas["prediction"].map({
    0.0: "Négatif",
    1.0: "Neutre",
    2.0: "Positif"
})

db["test_predictions"].drop()
db["test_predictions"].insert_many(test_pandas.to_dict("records"))
print(f"✅ {len(test_pandas)} prédictions sauvegardées dans MongoDB")

client.close()

# Libère le cache mémoire proprement
train_df.unpersist()
val_df.unpersist()
test_df.unpersist()

spark.stop()
print("\n🎉 Entraînement terminé avec succès !")