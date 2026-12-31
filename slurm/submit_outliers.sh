#!/bin/bash
#SBATCH --job-name=outliers
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=outliers_%j.out

module reset
module load Spark/4.0.1-foss-2024a-Java-21


spark-submit --conf spark.local.dir=/scratch/YOUR_USER/spark_tmp --master "local[$SLURM_CPUS_PER_TASK]" \
             --driver-memory 48g \
             --conf spark.sql.legacy.parquet.nanosAsLong=true \
             phase1_outliers.py
