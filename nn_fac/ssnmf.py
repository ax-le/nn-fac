# -*- coding: utf-8 -*-
"""
Semi-supervised Nonnegative Matrix Factorization (SSNMF).

Based on nmf.py (Jeremy Cohen, Axel Marmoret) : the data X (F x T) and a label matrix G (L x T) share the same
activations V, with a dictionary U for the data and a dictionary B for the labels.

# Note: not tested with torch backend actually!!!! Only numpy. TODO
"""

import random
import numpy as np
import tensorly as tl
import time
import warnings

import nn_fac.update_rules.nnls as nnls
import nn_fac.update_rules.mu as mu
import nn_fac.utils.beta_divergence as beta_div
import nn_fac.utils.errors as err
import nn_fac.utils.initialize_factors as init_factors
import nn_fac.utils.normalize_wh as normalize_wh
import nn_fac.utils.tensorly_additional_utils as tl_additional_utils
from nn_fac.utils.beta_divergence import gamma_beta

epsilon = 1e-12

def ssnmf(data, labels, rank, lambda_=1.0, init = "random", U_0 = None, V_0 = None, B_0 = None, n_iter_max=100, n_stepU=100, n_stepV=100, n_stepB=100,
          tol=1e-8, update_rule = "hals", beta = 2,
          sparsity_coefficients = [None, None], fixed_modes = [False, False, False], normalize = [False, False],
          update_order = "UV",
          verbose=False, return_costs=False, deterministic=False, seed=0, hals_inner_tol=1e-8, scale_init=True, eta=0.0, U_prox=None):
    r"""
    ==================================================
    Semi-Supervised Nonnegative Matrix Factorization
    ==================================================

    Joint factorization of a data matrix X (size F x T) and of a label matrix G (size L x T, e.g. the ground truth
    piano roll), sharing the activations V :

        X ~ U V    and    G ~ B V

    with U (F x r) the dictionary of the data, B (L x r) the dictionary of the labels and V (r x T) the activations.

    The objective function is:

        d_{\beta}(X | UV) + lambda_ * d_{\beta}(G | BV)
        + sparsity_coefficients[0] * (\sum\limits_{k = 0}^{r}||U[:,k]||_1)
        + sparsity_coefficients[1] * (\sum\limits_{k = 0}^{r}||V[k,:]||_1)
        + eta * ||U - U_prox||_F^2

    With d_{\beta} the elementwise $\beta$-divergence (the squared Frobenius norm for beta = 2, the only case handled by HALS).

    The factors are updated alternatively :
        - U : NNLS (HALS) or MU on X, V fixed (as in nmf),
        - B : NNLS (HALS) or MU on G, V fixed (no sparsity nor normalization),
        - V : both terms at once. For HALS, the problem is a NNLS on the stacked matrices
            [X ; sqrt(lambda_) G] ~ [U ; sqrt(lambda_) B] V.
          For MU, the weighted multiplicative update of the sum of both beta-divergences is used.

    B is updated just after U (the dictionaries are updated together), the order between the dictionaries and V being given by update_order.

    Parameters
    ----------
    data: nonnegative array
        The matrix X (F x T), which is factorized
    labels: nonnegative array
        The label matrix G (L x T), with the same number of columns (time frames) as data
    rank: integer
        The rank of the decomposition
    lambda_: nonnegative float
        Weight of the reconstruction of the labels in the objective function.
        lambda_ = 0 gives back an unsupervised NMF of the data (B is still fitted on the labels, but doesn't influence V).
        Default: 1.0
    init: "random" | "nndsvd" | "custom"
        Initialization of U and V, as in nmf.
        Default: random
    U_0, V_0: None or arrays of nonnegative floats
        Custom initializations of U and V, used only (and required) in "custom" init mode.
    B_0: None or array of nonnegative floats
        Custom initialization of B (L x r). If None (whatever the init mode), B is initialized by solving
        the NNLS G ~ B V_0 (n_stepB HALS steps from a random matrix), so that it is at the scale of V_0.
        Default: None
    n_iter_max: integer
        The maximal number of iteration before stopping the algorithm
        Default: 100
    n_stepU, n_stepV, n_stepB: integers
        The maximal numbers of iterations in the HALS updates of U, V and B.
        Default: 100
    tol: float
        Threshold on the improvement in cost function value between two iterations.
        Default: 1e-8
    update_rule: string "hals" | "hals_acc" | "mu"
        The chosen update rule (see nmf). HALS minimizes the Frobenius norm only (beta = 2).
        Default: "hals"
    beta: float
        The beta parameter for the beta-divergence, used by both terms of the objective.
        Default: 2
    sparsity_coefficients: List of float (two)
        The sparsity coefficients on U and V respectively (HALS only).
        Default: [None, None]
    fixed_modes: List of booleans (three)
        Whether U, V and B respectively are kept fixed.
        E.g. [True, False, True] estimates V with fixed dictionaries U and B.
        Default: [False, False, False]
    normalize: List of booleans (two)
        l1 normalization of the columns of U and/or the rows of V (as in nmf). B is never normalized :
        when U is normalized, the scale of the components is carried by V, and B adapts to it.
        Default: [False, False]
    update_order: string "UV" | "VU" | "WH" | "HW"
        Whether the dictionaries (U then B) are updated before V ("UV", "WH") or after ("VU", "HW").
        Default: "UV"
    verbose, return_costs, deterministic, seed, hals_inner_tol, scale_init:
        See nmf. scale_init only rescales (U_0, V_0) on the data (the labels are then fitted by B_0).
    eta: nonnegative float
        Weight of the proximal term eta * ||U - U_prox||_F^2, which keeps U close to a reference dictionary
        (e.g. the dictionary of the previous SSNMF in a cascade). HALS only (beta = 2) : the update of U is the NNLS
        [X, sqrt(eta) U_prox] ~ U [V, sqrt(eta) I], i.e. U V V^T + eta U = X V^T + eta U_prox column by column.
        0 disables it. Its scale is the one of the diagonal of V V^T (squared norms of the rows of V).
        Default: 0.0
    U_prox: None or array of nonnegative floats
        Reference dictionary of the proximal term (F x r). If None and eta > 0, the initial U (U_0) is used.
        Default: None

    Returns
    -------
    U, V, B: arrays
        Factors of the SSNMF
    cost_fct_vals: list (if return_costs)
        The cost function values, for every iteration of the algorithm.
    toc: list (if return_costs)
        The accumulated time for every iteration.

    Example
    -------
    >>> U, V, B = ssnmf(X, G, rank=88, lambda_=1.0, update_rule="hals", n_iter_max=100)
    >>> G_est = B @ V   # estimated labels
    """
    if labels.shape[1] != data.shape[1]:
        raise err.InvalidArgumentValue(f"The labels must have as many columns as the data : got {labels.shape[1]} and {data.shape[1]}.") from None
    if lambda_ < 0:
        raise err.InvalidArgumentValue(f"lambda_ must be nonnegative, got {lambda_}.") from None
    if fixed_modes is None or fixed_modes == []:
        fixed_modes = [False, False, False]
    if len(fixed_modes) != 3:
        raise err.InvalidArgumentValue(f"fixed_modes must contain 3 booleans (for U, V and B), got {fixed_modes}.") from None

    if min(data.shape) < rank:
        min_data = min(data.shape)
        rank = min_data
        warnings.warn(f"The rank is too high for the input matrix. It was set to {min_data} instead.")

    if deterministic:
        random.seed(seed)
        tl_additional_utils.set_random_state(seed)

    if init.lower() == "custom":
        if U_0 is None or V_0 is None:
            raise err.CustomNotValidFactors("Custom initialization, but (at least) one factor is set to 'None'")

    else:
        U_0, V_0 = init_factors.nmf_initialization(data, rank, init, deterministic=deterministic, seed=seed)
        if scale_init:
            U_0, V_0 = normalize_wh.scale_init(data, U_0, V_0, normalize if normalize else [False, False])

    if B_0 is None:
        # B at the scale of V_0 : NNLS G ~ B V_0 from a random matrix
        B_rand = tl.tensor(np.random.rand(labels.shape[0], rank) + epsilon, **tl.context(labels))
        B_0 = nnls.switch_alternate_hals(labels, B_rand, V_0, "U", maxiter=n_stepB, hals_inner_tol=hals_inner_tol)

    if eta < 0:
        raise err.InvalidArgumentValue(f"eta must be nonnegative, got {eta}.") from None
    if eta > 0:
        if update_rule not in ["hals", "hals_acc"]:
            raise err.InvalidArgumentValue("The proximal term on U (eta > 0) is only implemented for the HALS update rules.") from None
        if U_prox is None:
            U_prox = tl.copy(U_0)

    return compute_ssnmf(data, labels, rank, U_0, V_0, B_0, lambda_=lambda_, n_iter_max=n_iter_max, n_stepU=n_stepU, n_stepV=n_stepV, n_stepB=n_stepB,
                         tol=tol, update_rule = update_rule, beta = beta,
                         sparsity_coefficients = sparsity_coefficients, fixed_modes = fixed_modes, normalize = normalize,
                         update_order = update_order,
                         verbose=verbose, return_costs=return_costs, deterministic=deterministic, hals_inner_tol=hals_inner_tol,
                         eta=eta, U_prox=U_prox)

def compute_ssnmf(data, labels, rank, U_in, V_in, B_in, lambda_=1.0, n_iter_max=100, n_stepU=100, n_stepV=100, n_stepB=100, tol=1e-8,
                  update_rule = "hals", beta = 2,
                  sparsity_coefficients = [None, None], fixed_modes = [False, False, False], normalize = [False, False],
                  update_order = "UV",
                  verbose=False, return_costs=False, deterministic=False, hals_inner_tol=1e-8, eta=0.0, U_prox=None):
    """
    Computation of a semi-supervised NMF with U_in, V_in and B_in as initialization (see ssnmf for the parameters).

    Returns
    -------
    U, V, B: arrays
        Factors of the SSNMF
    cost_fct_vals: list (if return_costs)
        The cost function values, for every iteration of the algorithm.
    toc: list (if return_costs)
        The accumulated time at each iteration.
    """
    U = tl.copy(U_in)
    V = tl.copy(V_in)
    B = tl.copy(B_in)
    cost_fct_vals = []
    tic = time.time()
    toc = []

    if sparsity_coefficients == None:
        sparsity_coefficients = [None, None]
    if fixed_modes == None or fixed_modes == []:
        fixed_modes = [False, False, False]
    if normalize == None or normalize == False:
        normalize = [False, False]

    for iteration in range(n_iter_max):

        U, V, B, cost = one_ssnmf_step(data, labels, rank, U, V, B, lambda_, n_stepU, n_stepV, n_stepB, update_rule, beta,
                                       sparsity_coefficients, fixed_modes, normalize, deterministic, update_order, hals_inner_tol,
                                       eta=eta, U_prox=U_prox)

        toc.append(time.time() - tic)
        cost_fct_vals.append(float(cost)) # python float: avoids keeping 0-d (GPU) tensors in the list

        if verbose:
            if iteration == 0:
                print('Cost function value={}'.format(cost))
            else:
                if cost_fct_vals[-2] - cost_fct_vals[-1] > 0:
                    print('Cost function value={}, variation={}.'.format(
                            cost_fct_vals[-1], cost_fct_vals[-2] - cost_fct_vals[-1]))
                else:
                    # print in red when the cost increases (shouldn't happen)
                    print('\033[91m' + 'Cost function value={}, variation={}.'.format(
                            cost_fct_vals[-1], cost_fct_vals[-2] - cost_fct_vals[-1]) + '\033[0m')

        if iteration > 0 and abs(cost_fct_vals[-2] - cost_fct_vals[-1]) < tol:
            if verbose:
                print('Converged in {} iterations.'.format(iteration))
            break

    if return_costs:
        return tl.tensor(U), tl.tensor(V), tl.tensor(B), cost_fct_vals, toc
    else:
        return tl.tensor(U), tl.tensor(V), tl.tensor(B)

def mu_ssnmf_V(data, labels, U, V, B, lambda_, beta):
    """
    Multiplicative update of V for the objective d_beta(X | UV) + lambda_ * d_beta(G | BV) [Févotte & Idier 2011] :

        V <- V * [(U^T ((UV)^(beta-2) * X) + lambda_ B^T ((BV)^(beta-2) * G)) / (U^T (UV)^(beta-1) + lambda_ B^T (BV)^(beta-1))]^gamma(beta)
    """
    if beta < 0:
        raise err.InvalidArgumentValue("Invalid value for beta: negative one.") from None
    K_X = tl.dot(U, V)
    K_G = tl.dot(B, V)
    num = tl.dot(tl.transpose(U), (K_X ** (beta - 2)) * data) + lambda_ * tl.dot(tl.transpose(B), (K_G ** (beta - 2)) * labels)
    denom = tl.dot(tl.transpose(U), K_X ** (beta - 1)) + lambda_ * tl.dot(tl.transpose(B), K_G ** (beta - 1))
    return tl.clip(V * (num / denom) ** gamma_beta(beta), a_min=epsilon)

def one_ssnmf_step(data, labels, rank, U_in, V_in, B_in, lambda_, n_stepU, n_stepV, n_stepB, update_rule, beta,
                   sparsity_coefficients, fixed_modes, normalize, deterministic, update_order, hals_inner_tol=1e-8, eta=0.0, U_prox=None):
    """
    One pass of updates of U, B and V in SSNMF (see ssnmf for the parameters).

    Returns
    -------
    U, V, B: arrays
        Factors of the SSNMF
    cost_fct_val:
        The value of the cost function at this step (not normalized).
    """
    if update_rule not in ["hals", "hals_acc", "mu"]:
        raise err.InvalidArgumentValue(f"Invalid update rule: {update_rule}") from None
    if update_rule in ["hals", "hals_acc"] and beta != 2:
        raise err.InvalidArgumentValue(f"The hals is only valid for the frobenius norm, corresponding to the beta divergence with beta = 2. Here, beta was set to {beta}. To compute SSNMF with this value of beta, please use the mu update_rule.") from None
    if len(sparsity_coefficients) != 2:
        raise ValueError("SSNMF needs 2 sparsity coefficients (for U and V) to be performed")

    U = tl.copy(U_in)
    V = tl.copy(V_in)
    B = tl.copy(B_in)

    def dict_update(M, D, V, n_iter, sparsity_coefficient, normalize_D, D_in):
        # Update of a dictionary D (U on the data, or B on the labels) with V fixed
        match update_rule:
            case "hals":
                return nnls.switch_alternate_hals(M, D, V, "U", maxiter=n_iter, sparsity_coefficient=sparsity_coefficient, normalize=normalize_D,
                                                  nonzero=False, hals_inner_tol=hals_inner_tol)
            case "hals_acc":
                return nnls.switch_alternate_hals_acc(M, D_in, V, "U", maxiter=n_iter, alpha=0.5, delta=0.01,
                                                      sparsity_coefficient=sparsity_coefficient, normalize=normalize_D, nonzero=False,
                                                      deterministic=deterministic)
            case "mu":
                return mu.switch_alternate_mu(M, D, V, beta, "U", normalize=normalize_D)

    def V_update(U, V, B):
        match update_rule:
            case "hals" | "hals_acc":
                # NNLS on the stacked problem [X ; sqrt(lambda_) G] ~ [U ; sqrt(lambda_) B] V
                sq = lambda_ ** 0.5
                stacked_data = tl.concatenate([data, sq * labels], axis=0)
                stacked_dict = tl.concatenate([U, sq * B], axis=0)
                if update_rule == "hals":
                    return nnls.switch_alternate_hals(stacked_data, stacked_dict, V, "V", maxiter=n_stepV, sparsity_coefficient=sparsity_coefficients[1],
                                                      normalize=normalize[1], nonzero=False, hals_inner_tol=hals_inner_tol)
                return nnls.switch_alternate_hals_acc(stacked_data, stacked_dict, V, "V", maxiter=n_stepV, alpha=0.5, delta=0.01,
                                                      sparsity_coefficient=sparsity_coefficients[1], normalize=normalize[1], nonzero=False,
                                                      deterministic=deterministic)
            case "mu":
                V = mu_ssnmf_V(data, labels, U, V, B, lambda_, beta)
                return normalize_wh.l1_normalize(V, axis=1) if normalize[1] else V

    def dicts_update(U, B, V):
        if not fixed_modes[0]:
            if eta > 0:
                # Proximal term eta ||U - U_prox||^2 : NNLS [X, sqrt(eta) U_prox] ~ U [V, sqrt(eta) I]
                sq_eta = eta ** 0.5
                U = dict_update(tl.concatenate([data, sq_eta * U_prox], axis=1), U,
                                tl.concatenate([V, sq_eta * tl.eye(rank, **tl.context(V))], axis=1), n_stepU, sparsity_coefficients[0], normalize[0], U_in)
            else:
                U = dict_update(data, U, V, n_stepU, sparsity_coefficients[0], normalize[0], U_in)
        if not fixed_modes[2]:
            B = dict_update(labels, B, V, n_stepB, None, False, B_in)
        return U, B

    if all(fixed_modes):
        raise err.InvalidArgumentValue("All factors are fixed, nothing to update.")

    match update_order:
        case "UV" | "WH":
            U, B = dicts_update(U, B, V)
            if not fixed_modes[1]:
                V = V_update(U, V, B)
        case "VU" | "HW":
            if not fixed_modes[1]:
                V = V_update(U, V, B)
            U, B = dicts_update(U, B, V)
        case _:
            raise err.InvalidArgumentValue(f"Invalid update order: {update_order}. Should be 'UV', 'VU', 'WH', or 'HW'") from None

    # Replace None sparsity entries with 0 for cost computation
    sparsity_coefficients = [0 if coeff is None else coeff for coeff in sparsity_coefficients]

    if update_rule in ["hals", "hals_acc"]:  # Both HALS variants minimise the Frobenius norm
        cost = (tl.norm(data - tl.dot(U, V), order=2) ** 2 + lambda_ * tl.norm(labels - tl.dot(B, V), order=2) ** 2
                + 2 * (sparsity_coefficients[0] * tl.norm(U, order=1) + sparsity_coefficients[1] * tl.norm(V, order=1)))
        if eta > 0:
            cost = cost + eta * tl.norm(U - U_prox, order=2) ** 2
    elif update_rule == "mu":
        cost = beta_div.beta_divergence(data, tl.dot(U, V), beta) + lambda_ * beta_div.beta_divergence(labels, tl.dot(B, V), beta)

    return U, V, B, cost

if __name__ == "__main__":
    np.random.seed(42)
    m, n, n_labels, rank = 100, 200, 10, 5
    W_0, H_0, B_0 = np.random.rand(m, rank), np.random.rand(rank, n), np.random.rand(n_labels, rank) # Example input matrices
    data = W_0@H_0 + 1e-2*np.random.rand(m,n)  # Example input matrix
    labels = B_0@H_0

    U, V, B = ssnmf(data, labels, rank, lambda_=1.0, beta = 2, update_rule = "hals", n_iter_max = 100, init="random", verbose = True)
    U, V, B = ssnmf(data, labels, rank, lambda_=1.0, beta = 1, update_rule = "mu", n_iter_max = 100, init="random", verbose = True)
