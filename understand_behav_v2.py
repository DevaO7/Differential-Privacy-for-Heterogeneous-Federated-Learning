import numpy as np
from scipy.special import gammaln, logsumexp
import math
import matplotlib.pyplot as plt
import pickle


s = 0.2
M = 100
K = 5
l = 0.2
T = 250

sigma_gaussian = 60.0
sigma_gaussian_actual = sigma_gaussian * np.sqrt(s * M)


def logcomb(n, k):
    """Returns the logarithm of comb(n,k)"""
    return (gammaln(n + 1) - gammaln(n - k + 1) - gammaln(k + 1))


def RDP_epsilon_bound_gaussian(alpha):
    """Returns the epsilon RDP bound for Gaussian mechanism with std parameter sigma_gaussian_actual"""
    return 0.5 * alpha / (sigma_gaussian_actual ** 2)


def cgf_subsampling_for_int_alpha(alpha: int, eps_func, sub_ratio):
    """
    Parameters:
    :param alpha: int, >1
    :param eps_func: fun(float->float), epsilon RDP bound evaluation function
    :param sub_ratio: subsampling ratio

    Returns a tight upper bound of the CGF(alpha) for the s-subsampled eps_func(alpha),
    ie (alpha-1)*eps_subsampled(alpha)"""
    alpha = int(alpha)
    log_moment_two = 2 * np.log(sub_ratio) + logcomb(alpha, 2) + np.minimum(
        np.log(4) + eps_func(2.) + np.log(1 - np.exp(-eps_func(2.))), eps_func(2.) + np.log(2))
    log_moment_j = lambda j: np.log(2) + (j - 1) * eps_func(j) + j * np.log(sub_ratio) + logcomb(alpha, j)
    all_log_moments_j = [log_moment_j(j) for j in range(3, alpha + 1, 1)]
    return logsumexp([0, log_moment_two] + all_log_moments_j)


def intermediate_epsilon_rdp_bound_for_int_alpha(alpha: int):
    """
    Parameters:
    :param alpha: int, >1

    Returns an upper RDP epsilon bound after K composed s-subsampled Gaussian mechanisms.
    """
    return K * cgf_subsampling_for_int_alpha(alpha, RDP_epsilon_bound_gaussian, s) / (alpha - 1)



def epsilon_rdp_bound_for_int_alpha(alpha: int):
    """
    Parameters:
    :param alpha: int, >1

    Returns an upper RDP epsilon bound after T composed l-subsampled [K composed s-subsampled Gaussian mechanisms].
    """
    return cgf_subsampling_for_int_alpha(alpha, intermediate_epsilon_rdp_bound_for_int_alpha, l) / (alpha - 1)




alphas = np.logspace(np.log10(2.001), 6, num=25)
rdp_epsilons = []


for alpha in alphas:
    if alpha == 1:
        alpha += 1
    rdp_eps = cgf_subsampling_for_int_alpha(alpha, intermediate_epsilon_rdp_bound_for_int_alpha, l) / (alpha - 1)
    print(f"Alpha: {alpha}, RDP Epsilon: {rdp_eps}")
    rdp_epsilons.append(rdp_eps)


with open("Differential-Privacy-for-Heterogeneous-Federated-Learning/temp_results/rdp_epsilon_vs_alpha.pkl", "wb") as f:
    pickle.dump((alphas, rdp_epsilons), f)

plt.plot(alphas, rdp_epsilons)
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Alpha')
plt.ylabel('RDP Epsilon')
plt.title('RDP Epsilon vs Alpha for s-subsampled Gaussian Mechanism')
plt.grid(True)

plt.savefig("Differential-Privacy-for-Heterogeneous-Federated-Learning/temp_results/rdp_epsilon_vs_alpha.png", dpi=300, bbox_inches='tight')
