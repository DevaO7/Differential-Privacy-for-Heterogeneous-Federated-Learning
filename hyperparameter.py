import argparse
from simulate import simulate, simulate_cross_validation, find_optimum, compile_result, simulate_tuning



def run_hyperparameter_tuning(
        model, 
        dataset,
        algorithm,
        similarity,
        times,
        dp,
        sigma_gaussian,
        num_glob_iters,
        time,
        number,
        dim_pca, 
        nb_users,
        nb_samples,
        sample_ratio,
        local_updates,
        user_ratio,
        weight_decay,
        local_learning_rate,
        max_norm,
        dim_input,
        dim_output, 
        optimum, 
        tuning, 
        results, 
        multiplicative_factor, 
        alpha,
        beta,
        k_time
):

    # Initialize parameters
    femnist_dict = {"dataset": "Femnist",
                    "model": model,
                    "dim_input": 784,
                    "dim_pca": dim_pca,
                    "dim_output": 47,
                    "nb_users": nb_users,
                    "nb_samples": nb_samples,
                    "sample_ratio": sample_ratio,
                    "local_updates": local_updates,
                    "user_ratio": user_ratio,
                    "weight_decay": weight_decay,
                    "local_learning_rate": local_learning_rate,
                    "max_norm": max_norm}

    # MNIST DATA
    # Potential models : mclr, NN1, NN1_PCA

    mnist_dict = {"dataset": "Mnist",
                  "model": model,
                  "dim_input": 784,
                  "dim_pca": dim_pca,
                  "dim_output": 10,
                  "nb_users": nb_users,
                  "nb_samples": nb_samples,
                  "sample_ratio": sample_ratio,
                  "local_updates": local_updates,
                  "user_ratio": user_ratio,
                  "weight_decay": weight_decay,
                  "local_learning_rate": local_learning_rate,
                  "max_norm": max_norm}

    # CIFAR-10 DATA
    # Potential models : CNN

    cifar10_dict = {"dataset": "CIFAR_10",
                    "model": "CNN",
                    "dim_input": 1024,
                    "dim_pca": None,
                    "dim_output": 10,
                    "nb_users": nb_users,
                    "nb_samples": nb_samples,
                    "sample_ratio": sample_ratio,
                    "local_updates": local_updates,
                    "user_ratio": user_ratio,
                    "weight_decay": weight_decay,
                    "local_learning_rate": local_learning_rate,
                    "max_norm": max_norm}

    # SYNTHETIC DATA
    # only one model : mclr

    logistic_dict = {"dataset": "Logistic",
                     "model": "mclr",
                     "dim_input": dim_input,
                     "dim_pca": None,
                     "dim_output": dim_output,
                     "nb_users": nb_users,
                     "nb_samples": nb_samples,
                     "sample_ratio": sample_ratio,
                     "local_updates": local_updates,
                     "user_ratio": user_ratio,
                     "weight_decay": weight_decay,
                     "local_learning_rate": local_learning_rate,
                     "max_norm": max_norm}

    input_dict = {}

    if dataset == 'Femnist':
        input_dict = femnist_dict
    elif dataset == 'Mnist':
        input_dict = mnist_dict
    elif dataset == 'Logistic':
        input_dict = logistic_dict
    elif dataset == 'CIFAR_10':
        input_dict = cifar10_dict

    algorithms = ["FedAvg"]
    multiplicative_factor = (0.02/user_ratio)**0.5
    # local_learning_rate_list = [multiplicative_factor*i for i in [0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]]
    # Similarity - (0, 0)
    # [0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56] - Stopped
    # [0.32, 0.64, 1.28, 2.56] - stopped  - screen 5 - Need to stop when near 1.28 or 2.56 #TODO check which ones completed - 
    # [0.04, 0.08, 0.16] - stopped   - screen 6 - #TODO check which ones completed
    # [2.56] - stopped  - screen 8 - #TODO check which ones completed - screen8 log
    # [0.02] - stopped  - screen 9 - #TODO check which ones completed - screen9 log
    # [1.28] - Done - screen 2
    # [0.16] - Done - screen 3
    # [0.08] - Done - screen 3
    # [0.01] - running - screen (Not sure what I was trying here)
    # [0.64] - Completed - screen 2 
    # [2.56] - done/stopped - screen 4 (Not all of the user sampling ratios)
    # [0.02] - done/stopped - screen 3 (Not all of the user sampling ratios)
    # [5.12] - done/stopped - screen 5 (All users)
    # [10.24] - stopped - screen 6 (All users)
    # [0.04] - done/stopped - screen 1 (From 0.04 user sampling ratio)
    # [10.24] - done/stopped - screen 2 (From 0.04 user sampling ratio)
    # [0.32] - done/stopped - screen 6 (From 0.04 user sampling ratio)
    # [0.32] - done/stopped - screen 6 (From 0.04 user sampling ratio)

    # FEMNIST
    # [0.16] - stopped - screen 1 - 5 Local Rounds
    # [0.16] - done - screen 2 - 50 Local Rounds
    # [0.08, 0.32] - done - screen 3 - 50 Local Rounds
    # [1.28] - running - screen 5 - 50 Local Rounds


    # Similarity - (1.0, 1.0)
    # [0.005] - currently tuning - screen 7
    # [0.01] - stopped - screen 8
    # [10.24] - running - screen 1 (All users)
    # [5.12] - running - screen 7 (All users)
    local_learning_rate_list = [10.24]
    # local_learning_rate_list = [0.08]
    noise = False

    alphas = [alpha]  # heterogeneity : between models
    betas = [beta]

    similarities = [similarity]

    if dataset in ['Logistic']:
        similarities = list(zip(alphas, betas))
    

    if optimum:
        if dataset in ['Femnist', 'Mnist', 'CIFAR_10']:
            for similarity in similarities:
                find_optimum(dataset=dataset, model=input_dict["model"], number=number,
                                dim_input=input_dict["dim_input"],
                                dim_output=input_dict["dim_output"], similarity=similarity, dim_pca=dim_pca)

        if dataset in ['Logistic']:
            for similarity in similarities:
                alpha, beta = similarity
                find_optimum(dataset=dataset, model=logistic_dict["model"], number=number,
                                dim_input=logistic_dict["dim_input"],
                                dim_output=logistic_dict["dim_output"], alpha=alpha, beta=beta)
                
    elif tuning:
        if dataset in ['Femnist', 'Mnist', 'CIFAR_10']:
            for similarity in similarities:
                for algorithm in algorithms:
                    for lr in local_learning_rate_list:
                        input_dict["local_learning_rate"] = lr
                        print("Hyperparameter :{}".format(lr))
                        simulate_tuning(**input_dict, algorithm=algorithm, similarity=similarity,
                                                    noise=noise, times=times, dp=dp,
                                                    sigma_gaussian=sigma_gaussian,
                                                    num_glob_iters=num_glob_iters)

        if dataset in ['Logistic']:
            for similarity in similarities:
                alpha, beta = similarity
                for algorithm in algorithms:
                    for lr in local_learning_rate_list:
                        input_dict["local_learning_rate"] = lr
                        print("Hyperparameter :{}".format(lr))
                        simulate_cross_validation(**input_dict, algorithm=algorithm, noise=noise,
                                                    times=times, dp=dp, sigma_gaussian=sigma_gaussian,
                                                    alpha=alpha, beta=beta,
                                                    similarity=similarity, number=number, num_glob_iters=num_glob_iters, k_time=k_time) 
    elif results:
        for similarity in similarities:
            if dataset in ['Logistic']:
                alpha, beta = similarity
                similarity = None
            for algorithm in algorithms:
                validation_set = False
                compile_result(**input_dict, algorithm=algorithm, noise=noise, times=times, dp=dp, sigma_gaussian=sigma_gaussian,
                       alpha=alpha, beta=beta,
                       similarity=similarity, number=number, num_glob_iters=num_glob_iters, validation_set=validation_set)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--times", type=int, default=3, help="Number of random runs for each setting")
    parser.add_argument("--time", type=int, default=None, choices=[None, 0, 1, 2],
                        help="(<times) : used to process the run chosen independently from the others. If None, every run is performed")
    parser.add_argument("--num_glob_iters", type=int, default=250, help="T: Number of communication rounds")
    parser.add_argument("--k_time", type=int, default=0, help="K-fold number for cross-validation")

    parser.add_argument("--dataset", type=str, default="Logistic", choices=["Femnist", "Logistic", "CIFAR_10", "Mnist"])
    parser.add_argument("--algo", type=str, default="FedAvg", choices=["FedSGD", "FedAvg", "SCAFFOLD-warm", "SCAFFOLD"])
    parser.add_argument("--model", type=str, default="mclr", choices=["mclr", "NN1", "NN1_PCA", "CNN"],
                        help="Chosen model. If using PCA on data, add '_PCA' at the end of the name.")
    parser.add_argument("--similarity", type=float, default=0.1,choices=[0.0, 0.1, 1.0],
                        help="Level of similarity between user data (for Femnist, Mnist, CIFAR_10 datasets)")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Level of heterogeneity between user model (for Logistic dataset), -1 for iid models")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Level of heterogeneity between user data (for Logistic dataset), -1 for iid data")
    parser.add_argument("--number", type=int, default=0,
                        help="Id of dataset (used to avoid overwriting if same similarity parameters are used)")

    parser.add_argument("--nb_users", type=int, default=100, help="M: Number of all users for FL")
    # In the paper: FEMNIST : 40 users / Logistic : 100 users
    parser.add_argument("--user_ratio", type=float, default=0.02,
                        help="l: Subsampling ratio for users at each communication round")
    parser.add_argument("--nb_samples", type=int, default=5000,
                        help="R: Number of all data points by user (conditionally to same_sample_size)")
    # In the paper: FEMNIST : 2500 samples / Logistic : 5000 samples
    parser.add_argument("--sample_ratio", type=float, default=0.2,
                        help="s: Subsampling ratio for data points at each local update")
    parser.add_argument("--local_updates", type=int, default=5,
                        help="K: Number of local updates per selected user (local_epochs=local_updates*sample_ratio)")

    # For Logistic dataset generation
    parser.add_argument("--dim_input", type=int, default=40, help="For synthetic data : size of data points")
    parser.add_argument("--dim_output", type=int, default=10, help="For synthetic data : nb of labels")
    parser.add_argument("--same_sample_size", type=int, default=1,
                        help="For synthetic data (generation): same sample size for all users?")
    # For both datasets generation
    parser.add_argument("--normalise", type=int, default=1,
                        help="If 1: Normalise every input at the generation of the data")
    parser.add_argument("--standardize", type=int, default=1,
                        help="If 1: Standardize the features by user at the generation of the data")

    parser.add_argument("--weight_decay", type=float, default=5e-3, help="Regularization term")
    parser.add_argument("--local_learning_rate", type=float, default=1.0,
                        help="Multiplicative factor in the learning rate for local updates (TO TUNE)")
    parser.add_argument("--max_norm", type=float, default=1.0,
                        help="Gradient clipping value (not used with the heuristic implemented by default)")

    parser.add_argument("--dp", type=str, default="Gaussian", choices=["None", "Gaussian"],
                        help="Differential Privacy or not")
    parser.add_argument("--sigma_gaussian", type=float, default=60.0, help="Gaussian standard deviation for DP noise")

    parser.add_argument("--dim_pca", type=int, default=60,
                        help="Nb of components for generate_pca (for MNIST and FEMNIST data)")
    parser.add_argument("--optimum", type=int, default=0,
                        help="True to train the model in a centralized setting and save the best model (data needed)")
    parser.add_argument("--tuning", type=int, default=0,
                        help="True to run tuning of hyperparameter 'local_learning_rate' (data needed)")
    parser.add_argument("--results", type=int, default=0,
                        help="Get results and plot")
    parser.add_argument("--multiplicative_factor", type=float, default=1.0)

    args = parser.parse_args()

    run_hyperparameter_tuning(
        args.model, 
        args.dataset,
        args.algo,
        args.similarity,
        args.times,
        args.dp,
        args.sigma_gaussian,
        args.num_glob_iters,
        args.time,
        args.number,
        args.dim_pca,
        args.nb_users,
        args.nb_samples,
        args.sample_ratio,
        args.local_updates,
        args.user_ratio,
        args.weight_decay,
        args.local_learning_rate,
        args.max_norm,
        args.dim_input,
        args.dim_output, 
        args.optimum, 
        args.tuning,
        args.results, 
        args.multiplicative_factor, 
        args.alpha,
        args.beta, 
        args.k_time
        )
    
