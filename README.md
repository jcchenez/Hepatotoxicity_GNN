#train model
python src/train.py \
--data data/hepatotox.csv \
--split scaffold \
--epochs 50 \
--batch_size 64 \
--outdir results






Example predictions for 
Omeprazole, 
Indobufen, 
Clopidogrel 
yield hepatotoxicity probabilities around 0.40, with low-support flags due to limited similarity to the training set. These examples highlight the importance of applicability-domain checks when interpreting GNN predictions on out-of-distribution compounds.

Aspirin	low predicted risk but outside training domain
Atorvastatin	low predicted risk but outside training domain
#predict molecules
python src/predict.py \
  --model_dir results/models \
  --input_csv test/molecules.csv \
  --out_csv test/predictions.csv \
  --ad_train data/hepatotox.csv \
  --ad_threshold 0.35
