#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p final_logs
trap 'echo; echo "Stopping all background jobs..."; kill 0' SIGINT SIGTERM

# For running tunning experiments from a specific cross validation point

# CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.02 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen6_s0_0_u0.02_lr2.56 2>&1 &
# CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.04 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen6_s0_0_u0.04_lr2.56 2>&1 &
CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.06 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.06_lr10.24 2>&1 &
# CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.08 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.08_lr10.24 2>&1 &
CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.1 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.1_lr10.24 2>&1 &
CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.13 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.13_lr10.24 2>&1 &
CUDA_VISIBLE_DEVICES=4 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.15 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.15_lr10.24 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.17 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.17_lr10.24 2>&1 &
CUDA_VISIBLE_DEVICES=5 PYTHONUNBUFFERED=1 python hyperparameter.py --times 3 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.21 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/screen7_s0_0_u0.21_lr10.24 2>&1 &

wait
echo "All jobs finished"


# For compiling results for FEMNIST

# CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 0 --results 1 --dataset Femnist --model NN1_PCA --user_ratio 0.1 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 



# For compiling results for Logistic

# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --times 1 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.21 --tuning 0 --results 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 









# Used for running for compiling final results (Nov 23)

# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --times 1 --alpha 0.0 --beta 0.0 --k_time 0 --user_ratio 0.04 --tuning 1 --dataset Logistic --nb_users 100 --nb_samples 5000 --local_updates 5 --sigma_gaussian 60 > final_logs/temp 2>&1 &




# # Femnist | Similarity 1.0 | DP Gaussian | Sigma 30.0 | Local Updates 50 

# CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.025 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen7femnist_s1_u1_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.05 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen7femnist_s1_u2_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.075 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen6femnist_s1_u3_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.1 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen6femnist_s1_u4_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.125 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen6femnist_s1_u5_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.15 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen6femnist_s1_u6_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.175 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen6femnist_s1_u7_0.04 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --similarity 1.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.2 --nb_users 40 --dim_pca 60 --nb_samples 2500 --algo FedAvg --sample_ratio 0.2 --num_glob_iters 250 --times 3 --dp Gaussian --sigma_gaussian 30. --local_updates 50 > final_logs/screen6femnist_s1_u8_0.04 2>&1 &





















# The FEMNIST command that works 
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python main.py --tuning 1 --dataset Femnist --model NN1_PCA --similarity 1.0 --nb_users 40 --user_ratio 0.2 --nb_samples 2500 --sample_ratio 0.2 --dim_pca 60 --algo FedAvg --times 3 --dp Gaussian --sigma_gaussian 30. --num_glob_iters 100 --local_updates 50 > final_logs/debug_0.0625 2>&1 &

# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.05 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_2_c1 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.075 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_3_c1 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.1 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_4_c1 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.125 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_5_c1 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.15 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_6_c1 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.175 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_7_c1 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python hyperparameter.py --similarity 0.0 --tuning 1 --dataset Femnist --model NN1_PCA --user_ratio 0.2 --nb_users 40 --dim_pca 60 --num_glob_iters 250 --local_updates 5 > final_logs/screen1femnist_0_8_c1 2>&1 &





# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.02 --tuning 1 > final_logs/screen7_1_1_0.02_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 4 --user_ratio 0.04 --tuning 1 > final_logs/screen3_0_0_0.04_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.06 --tuning 1 > final_logs/screen3_0_0_0.06_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.08 --tuning 1 > final_logs/screen3_0_0_0.08_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.1 --tuning 1 > final_logs/screen3_0_0_0.1_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.13 --tuning 1 > final_logs/screen3_0_0_0.13_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 1 --user_ratio 0.15 --tuning 1 > final_logs/screen3_0_0_0.15_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 1 --user_ratio 0.17 --tuning 1 > final_logs/screen3_0_0_0.17_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 1 --user_ratio 0.21 --tuning 1 > final_logs/screen3_0_0_0.21_0.32c7 2>&1 &







# For compiling results 

# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.02 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.04 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.06 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.08 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.1 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.13 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.15 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.17 --results 1 
# CUDA_VISIBLE_DEVICES=2 python hyperparameter.py --alpha 0.0 --beta 0.0 --user_ratio 0.21 --results 1 



# For running tunning experiments from a specific cross validation point

# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.02 --tuning 1 > final_logs/screen7_1_1_0.02_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 4 --user_ratio 0.04 --tuning 1 > final_logs/screen6_0_0_0.04_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.06 --tuning 1 > final_logs/screen6_0_0_0.06_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.08 --tuning 1 > final_logs/screen6_0_0_0.08_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.1 --tuning 1 > final_logs/screen6_0_0_0.1_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 2 --user_ratio 0.13 --tuning 1 > final_logs/screen6_0_0_0.13_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 1 --user_ratio 0.15 --tuning 1 > final_logs/screen6_0_0_0.15_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 1 --user_ratio 0.17 --tuning 1 > final_logs/screen6_0_0_0.17_0.32c7 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --alpha 0.0 --beta 0.0 --k_time 1 --user_ratio 0.21 --tuning 1 > final_logs/screen6_0_0_0.21_0.32c7 2>&1 &

















#!/usr/bin/env bash
# set -euo pipefail
# export CUDA_DEVICE_ORDER=PCI_BUS_ID
# mkdir -p final_logs
# trap 'echo; echo "Stopping all background jobs..."; kill 0' SIGINT SIGTERM

# # CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.02 --tuning 1 > final_logs/screen7_1_1_0.02_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.04 --tuning 1 > final_logs/screen7_1_1_0.04_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.06 --tuning 1 > final_logs/screen7_1_1_0.06_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.08 --tuning 1 > final_logs/screen7_1_1_0.08_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.1 --tuning 1 > final_logs/screen7_1_1_0.1_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.13 --tuning 1 > final_logs/screen7_1_1_0.13_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.15 --tuning 1 > final_logs/screen7_1_1_0.15_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.17 --tuning 1 > final_logs/screen7_1_1_0.17_5.12c11 2>&1 &
# CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 python hyperparameter.py --user_ratio 0.21 --tuning 1 > final_logs/screen7_1_1_0.21_5.12c11 2>&1 &


# wait
# echo "All jobs finished"
