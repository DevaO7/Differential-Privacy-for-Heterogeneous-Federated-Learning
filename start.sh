#!/usr/bin/env bash
set -e
mkdir -p logs


CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 \
python hyperparameter.py \
  --user_ratio 0.03 \
  --tuning 1 \
  --times 3 \
  --num_glob_iters 1 \
  --dataset Logistic \
  --algo FedAvg \
  --model mclr \
  --similarity 0.1 \
  --alpha 1.0 \
  --beta 1.0 \
  --number 0 \
  --nb_users 100 \
  --nb_samples 5000 \
  --sample_ratio 0.2 \
  --local_updates 1 \
  --dp Gaussian \
  --sigma_gaussian 60.0 \
  --optimum 0 \
  --results 0 \
  --multiplicative_factor 1.0 \
  >> logs/pipelinecheck.log 2>&1
