#!/usr/bin/env python
from flearn.servers.optimum import Optim
from flearn.servers.server_avg import FedAvg
from flearn.servers.server_scaffold import SCAFFOLD
from flearn.trainmodel.models import *
from utils.plot_utils import *
from utils.autograd_hacks import *
import torch
import matplotlib.cm as cm
import pandas as pd


# CHANGES
# - Cross Validation is only executed for one fold




def read_cross_validation_results(num_glob_iters, algorithm, dataset, times, similarity, noise, number, dp,
                                sigma_gaussian, local_updates, sample_ratio, user_ratio, model, nb_fold, nb_users, nb_samples):

    # TODO fixed
    # file_name = "./results_tuning/" + model + "/" + dataset + '_' + algorithm
    # file_name += "_" + str(similarity) + "s"
    # file_name += "_" + str(local_updates) + "K"
    # file_name += "_" + str(sample_ratio) + "sr"
    # file_name += "_" + str(user_ratio) + "ur"
    # if dp != "None":
    #     file_name += "_" + str(sigma_gaussian) + dp
    # if noise:
    #     file_name += '_noisy'
    # file_name += ".txt"
    setting = f'{model}_{num_glob_iters}T_{local_updates}K_{sample_ratio}sr_{sigma_gaussian}{dp}_{nb_users}nbusers_{nb_samples}nbsamples'
    folder_path = os.path.join("./final_tuning_results",  algorithm, dataset, setting, f'{similarity}', f'{user_ratio}' + 'ur')
    file_name = os.path.join(folder_path, 'summary_final.txt')
    # Read the File 
    try:
        with open(file_name, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print("File not found: ", file_name)

    # TO_DO: Robust averaging needs to be implemented
    hyp_acc = {}
    for line in lines:
        hyp = line.split(':')[1].split('-')[0].strip()
        acc = float(line.split(':')[2].split('+/-')[0])
        if hyp in hyp_acc:
            hyp_acc[hyp][0] += acc
            hyp_acc[hyp][1] += 1
        else:
            hyp_acc[hyp] = [0, 1]
            hyp_acc[hyp][0] = acc
    
    final_hyper_list = {}
    for hyp in hyp_acc:
        final_hyper_list[float(hyp)] = (hyp_acc[hyp][0] / hyp_acc[hyp][1])
    sorted_hyper = dict(sorted(final_hyper_list.items(), key=lambda item: item[0]))
    return sorted_hyper, folder_path



def average_values(cumulative_results_for_plot, local_learning_rate, model_name, algorithm, dataset, similarity, local_updates, sample_ratio, user_ratio, dp, sigma_gaussian, noise, num_glob_iters, nb_users, nb_samples):

    metrics = ["global_accuracy", "train_accuracy", "train_loss", "test_loss", "train_discrepancy"]
    
    # folder_dir =  "./results_tuning/" + model_name + "/" + algorithm + '/'+ dataset
    # folder_dir += "_" + str(similarity) + "s"
    # folder_dir += "_" + str(local_updates) + "K"
    # folder_dir += "_" + str(sample_ratio) + "sr"
    # folder_dir += "_" + str(user_ratio) + "ur"
    # if dp != "None":
    #     folder_dir += "_" + str(sigma_gaussian) + dp
    # if noise:
    #     folder_dir += '_noisy'


    # # Create a save path directory
    # save_dir = os.path.join(folder_dir, str(local_learning_rate) + 'lr', 'cumulative', 'values')
    # os.makedirs(save_dir, exist_ok=True)


    setting = f'{model_name}_{num_glob_iters}T_{local_updates}K_{sample_ratio}sr_{sigma_gaussian}{dp}_{nb_users}nbusers_{nb_samples}nbsamples'
    folder_path = os.path.join("./final_tuning_results",  algorithm, dataset, setting, f'{similarity}', f'{user_ratio}' + 'ur')
    folds = os.listdir(os.path.join(folder_path, str(local_learning_rate) + 'lr'))
    save_dir = os.path.join(folder_path, str(local_learning_rate) + 'lr')
    os.makedirs(save_dir, exist_ok=True)

    cumulative_results_for_plot[str(local_learning_rate)] = {}
    data = {}

    # for metric in metrics:
    #     cumulative_results_for_plot[str(local_learning_rate)][metric] = np.zeros(num_glob_iters)
    #     for fold in folds:
    #         if fold.endswith('fold'):
    #             dir = os.path.join(folder_path, str(local_learning_rate) + 'lr', str(fold), 'values')
    #             data = np.load(os.path.join(dir, f"{metric}_{fold[0]}.npy"))
    #             cumulative_results_for_plot[str(local_learning_rate)][metric] += data / len(folds)
    
    for metric in metrics:
        cumulative_results_for_plot[str(local_learning_rate)][metric] = np.zeros(num_glob_iters)
        dir = os.path.join(folder_path, str(local_learning_rate) + 'lr', '0-fold', 'values')
        data = np.load(os.path.join(dir, f"{metric}_0.npy"))
        cumulative_results_for_plot[str(local_learning_rate)][metric] = data

    # for metric in metrics:
    #     plt.figure()
    #     plt.plot(cumulative_results_for_plot[str(local_learning_rate)][metric], label=f'Average {metric.replace("_", " ").title()}')
    #     plt.xlabel('Global Rounds')
    #     plt.ylabel(metric.replace("_", " ").title())
    #     plt.title(f'Average {metric.replace("_", " ").title()} over Folds')
    #     plt.legend()
    #     plt.grid()
    #     plot_path = os.path.join(save_dir, 'cumulative_plots')
    #     os.makedirs(plot_path, exist_ok=True)
    #     plt.savefig(os.path.join(plot_path, f"{metric}_avg.png"), dpi=300)
    #     plt.close()
        
    #     os.makedirs(os.path.join(save_dir, 'cumulative_values'), exist_ok=True)
    #     # Save the averaged data
    #     np.save(os.path.join(save_dir, 'cumulative_values', f"{metric}_avg.npy"), cumulative_results_for_plot[str(local_learning_rate)][metric])


    # for fold in folds:
    #     dir = os.path.join(folder_path, str(local_learning_rate) + 'lr', fold, 'values')
    #     for metric in metrics:
    #         data = np.load(os.path.join(dir, f"{metric}_{fold[0]}.npy"))


    # for file in files:
    #     if file.endswith('lr'):
    #         folds = os.listdir(os.path.join(folder_path, file))
    #         for fold in folds:
    #             for metric in metrics:
    #                 data = np.load(os.path.join(folder_path, file, fold, 'values', f"{metric}_{fold[0]}.npy"))


    

    # Load the files
    # files = os.listdir(os.path.join(folder_dir, str(local_learning_rate) + 'lr', 'values'))
    # for metric in metrics:
    #     metric_files = [f for f in files if f.startswith(metric) and f.endswith('.npy')]
    #     metric_data = []
    #     for file in metric_files:
    #         data = np.load(os.path.join(folder_dir, str(local_learning_rate) + 'lr', 'values', file))
    #         metric_data.append(data)
        
    #     # Convert to numpy array for easier manipulation
    #     metric_data = np.array(metric_data)
        
    #     # Average across the first axis (different runs)
    #     avg_data = np.mean(metric_data, axis=0)

    #     # Plot the averaged data
    #     plt.figure()
    #     plt.plot(avg_data, label=f'Average {metric.replace("_", " ").title()}')
    #     plt.xlabel('Global Rounds')
    #     plt.ylabel(metric.replace("_", " ").title())
    #     plt.title(f'Average {metric.replace("_", " ").title()} over Runs')
    #     plt.legend()
    #     plt.grid()
    #     plot_path = os.path.join(folder_dir, str(local_learning_rate) + 'lr', 'cumulative', 'plots')
    #     os.makedirs(plot_path, exist_ok=True)
    #     plt.savefig(os.path.join(plot_path, f"{metric}_avg.png"), dpi=300)
    #     plt.close()
        
    #     # Save the averaged data
    #     np.save(os.path.join(save_dir, 'cumulative_values', f"{metric}_avg.npy"), avg_data)

    #     # Append to return values
    #     cumulative_results_for_plot[str(local_learning_rate)].append(avg_data)


    return cumulative_results_for_plot



def compile_result(dataset, algorithm, model, dim_input, dim_pca, dim_output, nb_users, nb_samples,
                              sample_ratio, user_ratio, weight_decay, local_learning_rate, max_norm, local_updates,
                              noise, times, dp, sigma_gaussian, similarity=None, alpha=0., beta=0., number=0,
                              num_glob_iters=400, nb_fold=5, validation_set=False):
    
    
    if validation_set is False:
        if similarity is None:
            similarity = (alpha, beta)

        # Read and Load the Data
        hyp_acc, folder_dir = read_cross_validation_results(num_glob_iters, algorithm, dataset, times, similarity, noise, str(number), dp,
                                    sigma_gaussian, local_updates, sample_ratio, user_ratio, model, nb_fold, nb_users, nb_samples)

        # Create an appropriate file name
        file_name = "cumulative_results_final.txt"
        cumulative_results_for_plot = {}


        # Save the file 
        text = ['Dataset: {}, Algorithm: {}, Model: {}, Similarity: {}, Noise: {}, DP: {}, sigma_g: {}, K: {}, sr: {}, ur: {}\n'.format(
                    dataset, algorithm, model, similarity, noise, dp, sigma_gaussian, local_updates, sample_ratio, user_ratio)]
        for hyp in hyp_acc:
            text.append('Hyp: {}, Accuracy: {:.4f}\n'.format(hyp, hyp_acc[hyp]))
            cumulative_results_for_plot = average_values(cumulative_results_for_plot, hyp, model, algorithm, dataset, similarity, local_updates, sample_ratio, user_ratio, dp, sigma_gaussian, noise, num_glob_iters, nb_users, nb_samples)

        best_hyp = max(hyp_acc, key= lambda k: hyp_acc[k])
        best_acc = hyp_acc[best_hyp]
        text.append('Best Hyp: {}, Best Accuracy: {:.4f}\n'.format(best_hyp, best_acc))

        with open(os.path.join(folder_dir, file_name), 'a') as f:
            f.writelines(text)
        hyp_need = [0.64, 0.32, 1.28, 0.16, 2.56, 5.12]
        metrics = ["global_accuracy", "train_accuracy", "train_loss", "test_loss", "train_discrepancy"]
        for metric in metrics:
            for hyp in cumulative_results_for_plot:
                if float(hyp) in hyp_need:
                    plt.plot(cumulative_results_for_plot[hyp][metric], label=f'LR: {hyp}')
            plt.xlabel('Global Rounds')
            plt.ylabel(metric.replace("_", " ").title())
            plt.title(f'Average {metric.replace("_", " ").title()} over Learning Rates')
            plt.legend(fontsize=6, ncol=2)
            plt.grid()
            plt.savefig(os.path.join(folder_dir, f"{metric}_all_lr.png"), dpi=300)
            plt.close()
        # for metric in metrics:
        #     plt.figure(figsize=(10, 6)) # Make figure slightly wider
            
        #     # Create a color map based on the number of lines
        #     colors = cm.viridis(np.linspace(0, 1, len(hyp_need)))

        #     for idx, hyp in enumerate(hyp_need):
        #         # Ensure key is string if needed, or float
        #         # Assuming cumulative_results_for_plot uses the same keys as hyp_need
        #         data = cumulative_results_for_plot[str(hyp)][metric]
                
        #         # Create a Series to calculate rolling mean easily
        #         series = pd.Series(data)
        #         smoothed = series.rolling(window=smoothing_window).mean()
                
        #         # OPTIONAL: Plot raw data faintly in background
        #         # plt.plot(data, color=colors[idx], alpha=0.15, linewidth=1)
                
        #         # Plot the smoothed line boldly
        #         plt.plot(smoothed, 
        #                 label=f'LR: {hyp}', 
        #                 color=colors[idx], 
        #                 linewidth=2, 
        #                 alpha=0.9)

        #     plt.xlabel('Global Rounds', fontsize=12)
        #     plt.ylabel(metric.replace("_", " ").title(), fontsize=12)
        #     plt.title(f'Average {metric.replace("_", " ").title()} (Smoothed)', fontsize=14)
            
        #     # Improve Grid
        #     plt.grid(True, linestyle='--', alpha=0.6)
            
        #     # Improve Legend
        #     plt.legend(fontsize=10, ncol=1, loc='upper left') 

        #     # Remove top and right borders (spines) for a cleaner look
        #     plt.gca().spines['top'].set_visible(False)
        #     plt.gca().spines['right'].set_visible(False)

        #     plt.tight_layout()
        #     plt.savefig(os.path.join(folder_dir, f"{metric}_all_lr_cleaned.png"))
        #     plt.show()
    else:
        # Folder Directory
        setting = f'{model}_{num_glob_iters}T_{local_updates}K_{sample_ratio}sr_{sigma_gaussian}{dp}_{nb_users}nbusers_{nb_samples}nbsamples'
        folder_path = os.path.join("./final_tuning_results",  algorithm, dataset, setting, f'{similarity}', f'{user_ratio}' + 'ur')
        metrics = ["global_accuracy", "train_accuracy", "train_loss", "test_loss", "train_discrepancy"]
        cumulative_results_for_plot = {}
        # Plotting 
        folders = os.listdir(os.path.join(folder_path))
        for folder in folders:  
            if folder.endswith('lr'):
                cumulative_results_for_plot[folder[:-2]] = {}
                for metric in metrics:
                    dir = os.path.join(folder_path, folder, 'values')
                    data = np.load(os.path.join(dir, f"{metric}.npy"))
                    cumulative_results_for_plot[folder[:-2]][metric] = data
        save_dir = os.path.join(folder_path, 'validation_plots')
        os.makedirs(save_dir, exist_ok=True)
        for metric in metrics:
            for hyp in cumulative_results_for_plot:
                plt.plot(cumulative_results_for_plot[hyp][metric], label=f'LR: {hyp}')
            plt.xlabel('Global Rounds')
            plt.ylabel(metric.replace("_", " ").title())
            plt.title(f'Average {metric.replace("_", " ").title()} over Learning Rates (Validation Set)')
            plt.legend(fontsize=6, ncol=2)
            plt.grid()
            plt.savefig(os.path.join(save_dir, f"{metric}_all_lr_validation.png"), dpi=300)
            plt.close()
    

def find_optimum(dataset, model, number, dim_input, dim_output, dim_pca=None, similarity=None, alpha=0., beta=0.):
    torch.manual_seed(0)  # for initialisation of the models
    use_cuda = torch.cuda.is_available()

    # Generate model
    if model == "mclr":  # for Femnist, MNIST, Logistic datasets
        model = MclrLogistic(input_dim=dim_input, output_dim=dim_output), model

    if model == "NN1":  # for Femnist, MNIST datasets
        model = NN1(input_dim=dim_input, output_dim=dim_output), model

    if model == "NN1_PCA":  # for Femnist, MNIST dataset
        model = NN1_PCA(input_dim=dim_pca, output_dim=dim_output), model

    if model == "CNN":  # for CIFAR-10 dataset
        model = CNN(output_dim=dim_output), model

    if use_cuda:
        print("Using GPU")
    server = Optim(dataset, model, number, similarity, alpha, beta, dim_pca, use_cuda)
    server.train()


def simulate(dataset, algorithm, model, dim_input, dim_output, nb_users, nb_samples, sample_ratio, user_ratio,
             weight_decay, local_learning_rate, max_norm, local_updates, noise, times, dp, sigma_gaussian, dim_pca,
             similarity=None, alpha=0., beta=0., number=0, num_glob_iters=400, time=None, get_results_only=False):
    users_per_round = int(nb_users * user_ratio)
    L = weight_decay

    print("=" * 80)
    print("Summary of training process:")
    print(f"Algorithm: {algorithm}")
    if dp == "Gaussian":
        print(f"Differential Privacy : Gaussian Mechanism with sigma_g={sigma_gaussian}")
    else:
        print(f"Noise free version")
    print(f"Subset of users                : {users_per_round if users_per_round else 'all users'}")
    print(f"Number of local updates        : {local_updates}")
    print(f"Number of communication rounds : {num_glob_iters}")
    print(f"Dataset                        : {dataset}")
    if similarity is not None:
        print(f"Data Similarity                : {similarity}")
    else:
        print(f"Data Similarity                : {(alpha, beta)}")
    print(f"Local Model                    : {model}")
    print("=" * 80)

    beg = 0
    end = times

    # to process only 1 run
    if time is not None:
        beg = time
        end = min(time + 1, times)

    for i in range(beg, end):
        torch.manual_seed(0)  # for initialisation of the models
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            print("Using GPU")
        print("---------------Running time:------------", i)

        # Generate model
        # add_hooks: useful to get per-sample gradients

        if model == "mclr":  # for Femnist, MNIST, Logistic datasets
            model = MclrLogistic(input_dim=dim_input, output_dim=dim_output), model
            add_hooks(model[0])

        if model == "NN1":  # for Femnist, MNIST datasets
            model = NN1(input_dim=dim_input, output_dim=dim_output), model
            add_hooks(model[0])

        if model == "NN1_PCA":  # for Femnist, MNIST datasets
            model = NN1_PCA(input_dim=dim_pca, output_dim=dim_output), model
            add_hooks(model[0])

        if model == "CNN":  # for CIFAR-10 dataset
            model = CNN(output_dim=dim_output), model
            add_hooks(model[0])

        # select algorithm

        if algorithm == "FedAvg" or algorithm == "FedSGD":
            server = FedAvg(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                            local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round, similarity,
                            noise, i, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda)

        elif algorithm == "SCAFFOLD":
            server = SCAFFOLD(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                              local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round, similarity,
                              noise, i, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda, warm_start=False)

        elif algorithm == "SCAFFOLD-warm":
            server = SCAFFOLD(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                              local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round, similarity,
                              noise, i, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda, warm_start=True)
        if not get_results_only:
            server.train()

    # Average results

    if similarity is None:
        similarity = (alpha, beta)

    if alpha < 0. and beta < 0.:
        similarity = "iid"

    average_data(num_glob_iters=num_glob_iters, algorithm=algorithm, dataset=dataset, similarity=similarity,
                 noise=noise, times=times, number=str(number), dp=dp, sigma_gaussian=sigma_gaussian,
                 local_updates=local_updates, sample_ratio=sample_ratio, user_ratio=user_ratio, model_name=model[1])
    average_norms(num_glob_iters=num_glob_iters, algorithm=algorithm, dataset=dataset, similarity=similarity,
                  noise=noise, times=times, number=str(number), dp=dp, sigma_gaussian=sigma_gaussian,
                  local_updates=local_updates, sample_ratio=sample_ratio,user_ratio=user_ratio, model_name=model[1])


def simulate_cross_validation(dataset, algorithm, model, dim_input, dim_pca, dim_output, nb_users, nb_samples,
                              sample_ratio, user_ratio, weight_decay, local_learning_rate, max_norm, local_updates,
                              noise, times, dp, sigma_gaussian, similarity=None, alpha=0., beta=0., number=0,
                              num_glob_iters=400, nb_fold=5, k_time=0):
    users_per_round = int(nb_users * user_ratio)
    L = weight_decay

    print("=" * 80)
    print("Summary of training process:")
    print(f"Algorithm: {algorithm}")
    if dp == "Gaussian":
        print(f"Differential Privacy : Gaussian Mechanism with sigma_g={sigma_gaussian}")
    else:
        print(f"Noise free version")
    print(f"Subset of users                : {users_per_round if users_per_round else 'all users'}")
    print(f"Number of local updates        : {local_updates}")
    print(f"Number of communication rounds : {num_glob_iters}")
    print(f"Dataset                        : {dataset}")
    print(f"Data Similarity                : {similarity}")
    print(f"Local Model                    : {model}")
    print("=" * 80)


    for k_fold in np.arange(k_time, nb_fold):
        print("----------CROSS VALIDATION: {}/{} ".format(k_fold + 1, nb_fold))
        for i in range(times):
            torch.manual_seed(0)  # for initialisation of the models
            use_cuda = torch.cuda.is_available()
            if use_cuda:
                print("Using GPU")
            print("---------------Running time:------------", i)

            # Generate model
            if model == "mclr":  # for Femnist, MNIST, Logistic datasets
                model = MclrLogistic(input_dim=dim_input, output_dim=dim_output), model
                add_hooks(model[0])

            if model == "NN1":  # for Femnist, MNIST datasets
                model = NN1(input_dim=dim_input, output_dim=dim_output), model
                add_hooks(model[0])

            if model == "NN1_PCA":  # for Femnist, MNIST datasets
                model = NN1_PCA(input_dim=dim_pca, output_dim=dim_output), model
                add_hooks(model[0])

            if model == "CNN":  # for CIFAR-10 dataset
                model = CNN(output_dim=dim_output), model
                add_hooks(model[0])

            # select algorithm
            if algorithm == "FedAvg":
                server = FedAvg(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                                local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round,
                                similarity, noise, i, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda,
                                k_fold=k_fold, nb_fold=nb_fold, validation_set=False)

            elif algorithm == "SCAFFOLD":
                server = SCAFFOLD(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                                local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round,
                                similarity, noise, i, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda,
                                warm_start=False,
                                k_fold=k_fold, nb_fold=nb_fold)
            setting = f'{model[1]}_{num_glob_iters}T_{local_updates}K_{sample_ratio}sr_{sigma_gaussian}{dp}_{nb_users}nbusers_{nb_samples}nbsamples'
            folder_path = os.path.join("./final_tuning_results",  algorithm, dataset, setting, f'{similarity}', f'{user_ratio}' + 'ur', str(local_learning_rate) + 'lr', f'{k_fold}-fold')
            file_name = os.path.join(folder_path, f'results_{i}.h5')
            if os.path.exists(file_name):
                print(f"Results for time {i} already exist. Skipping training.")
                continue
            else:
                print(f"Training for time {i} and folding {k_fold}.")
                server.train()

        # Average results

        if similarity is None:
            similarity = (alpha, beta)

        if alpha < 0. and beta < 0.:
            similarity = "iid"

        average_data(num_glob_iters=num_glob_iters, algorithm=algorithm, dataset=dataset,
                    similarity=similarity, noise=noise, times=times, number=str(number), dp=dp,
                    sigma_gaussian=sigma_gaussian, local_updates=local_updates, sample_ratio=sample_ratio,
                    user_ratio=user_ratio,
                    cross_validation=True, k_fold=k_fold, nb_fold=nb_fold, local_learning_rate=local_learning_rate,
                    model_name=model[1], nb_users=nb_users, nb_samples=nb_samples)
        

def simulate_tuning(dataset, algorithm, model, dim_input, dim_pca, dim_output, nb_users, nb_samples,
                              sample_ratio, user_ratio, weight_decay, local_learning_rate, max_norm, local_updates,
                              noise, times, dp, sigma_gaussian, similarity=None, alpha=0., beta=0., number=0,
                              num_glob_iters=400, nb_fold=5, k_time=None):
    users_per_round = int(nb_users * user_ratio)
    L = weight_decay

    print("=" * 80)
    print("Summary of training process:")
    print(f"Algorithm: {algorithm}")
    if dp == "Gaussian":
        print(f"Differential Privacy : Gaussian Mechanism with sigma_g={sigma_gaussian}")
    else:
        print(f"Noise free version")
    print(f"Subset of users                : {users_per_round if users_per_round else 'all users'}")
    print(f"Number of local updates        : {local_updates}")
    print(f"Number of communication rounds : {num_glob_iters}")
    print(f"Dataset                        : {dataset}")
    if similarity is not None:
        print(f"Data Similarity                : {similarity}")
    else:
        print(f"Data Similarity                : {(alpha, beta)}")
    print(f"Local Model                    : {model}")
    print("=" * 80)

    torch.manual_seed(0)  # for initialisation of the models
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        print("Using GPU")
    # Generate model
    if model == "mclr":  # for Femnist, MNIST, Logistic datasets
        model = MclrLogistic(input_dim=dim_input, output_dim=dim_output), model
        add_hooks(model[0])

    if model == "NN1":  # for Femnist, MNIST datasets
        model = NN1(input_dim=dim_input, output_dim=dim_output), model
        add_hooks(model[0])

    if model == "NN1_PCA":  # for Femnist, MNIST datasets
        model = NN1_PCA(input_dim=dim_pca, output_dim=dim_output), model
        add_hooks(model[0])

    if model == "CNN":  # for CIFAR-10 dataset
        model = CNN(output_dim=dim_output), model
        add_hooks(model[0])

    # select algorithm
    if algorithm == "FedAvg":
        server = FedAvg(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                        local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round,
                        similarity, noise, times, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda,
                        k_fold=None, nb_fold=nb_fold, validation_set = True)

    elif algorithm == "SCAFFOLD":
        server = SCAFFOLD(dataset, algorithm, model, nb_users, nb_samples, user_ratio, sample_ratio, L,
                        local_learning_rate, max_norm, num_glob_iters, local_updates, users_per_round,
                        similarity, noise, None, dp, sigma_gaussian, alpha, beta, number, dim_pca, use_cuda,
                        warm_start=False,
                        k_fold=None, nb_fold=nb_fold)
    server.train()

        # Average results

    if similarity is None:
        similarity = (alpha, beta)

    if alpha < 0. and beta < 0.:
        similarity = "iid"

    average_data(num_glob_iters=num_glob_iters, algorithm=algorithm, dataset=dataset,
                similarity=similarity, noise=noise, times=times, number=str(number), dp=dp,
                sigma_gaussian=sigma_gaussian, local_updates=local_updates, sample_ratio=sample_ratio,
                user_ratio=user_ratio,
                cross_validation=False, k_fold=None, nb_fold=nb_fold, local_learning_rate=local_learning_rate,
                model_name=model[1], nb_users=nb_users, nb_samples=nb_samples, validation_set=True)