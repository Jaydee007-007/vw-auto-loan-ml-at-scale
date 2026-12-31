#!/bin/bash
# Reruns every final script in order. Each job waits for the jobs whose output it reads.
cd /scratch/YOUR_USER
mkdir -p spark_tmp
s() { sbatch --parsable "$@"; }

clean=$(s submit_clean.sh)
features=$(s --dependency=afterok:$clean submit_features.sh)
label=$(s --dependency=afterok:$clean submit_label.sh)
matrix=$(s --dependency=afterok:$features submit_matrix.sh)
diag=$(s --dependency=afterok:$features submit_diag.sh)
outliers=$(s --dependency=afterok:$features submit_outliers.sh)

reg1=$(s --dependency=afterok:$features submit_reg1.sh)
lasso=$(s --dependency=afterok:$reg1 submit_lasso.sh)
final=$(s --dependency=afterok:$reg1 submit_final.sh)
equation=$(s --dependency=afterok:$reg1 submit_equation.sh)

cls1=$(s --dependency=afterok:$label submit_cls1.sh)
logreg=$(s --dependency=afterok:$cls1 submit_logreg.sh)
tree=$(s --dependency=afterok:$cls1 submit_tree.sh)
rf=$(s --dependency=afterok:$cls1 submit_rf.sh)
gbt=$(s --dependency=afterok:$cls1 submit_gbt.sh)
mlp=$(s --dependency=afterok:$cls1 submit_mlp.sh)
compare=$(s --dependency=afterok:$logreg:$tree:$rf:$gbt:$mlp submit_compare.sh)
evaluate=$(s --dependency=afterok:$logreg:$tree:$rf:$gbt:$mlp submit_eval.sh)

km=$(s --dependency=afterok:$features submit_km.sh)
gmm2=$(s --dependency=afterok:$km submit_gmm2.sh)
gmm3=$(s --dependency=afterok:$features submit_gmm3.sh)
groups=$(s --dependency=afterok:$km:$label submit_groups.sh)
assign=$(s --dependency=afterok:$km submit_assign.sh)

{
echo "clean $clean"; echo "features $features"; echo "label $label"; echo "matrix $matrix"
echo "diag $diag"; echo "outliers $outliers"; echo "reg1 $reg1"; echo "lasso $lasso"
echo "final $final"; echo "equation $equation"; echo "cls1 $cls1"; echo "logreg $logreg"
echo "tree $tree"; echo "rf $rf"; echo "gbt $gbt"; echo "mlp $mlp"; echo "compare $compare"
echo "eval $evaluate"; echo "km $km"; echo "gmm2 $gmm2"; echo "gmm3 $gmm3"
echo "groups $groups"; echo "assign $assign"
} | tee run_all_jobs.txt
