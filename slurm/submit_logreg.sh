#!/bin/bash
#SBATCH --job-name=logreg
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logreg_%j.out

module reset
module load Spark/4.0.1-foss-2024a-Java-21


spark-submit --conf spark.local.dir=/scratch/YOUR_USER/spark_tmp --master "local[$SLURM_CPUS_PER_TASK]" \
             --driver-memory 48g \
             --conf spark.sql.legacy.parquet.nanosAsLong=true \
             phase3_logreg.py
