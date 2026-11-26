# -*- coding: utf-8 -*-
"""
Created on Tue Jun 11 15:49:25 2019

@author: amarmore

# Note: not tested with torch backend actually!!!! Only numpy. TODO

"""

import random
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

def nmf(data, rank, init = "random", U_0 = None, V_0 = None, n_iter_max=100, n_stepU=100, n_stepV=100, tol=1e-8,
        update_rule = "hals", beta = 2,
        sparsity_coefficients = [None, None], fixed_modes = [False, False], normalize = [False, False],
        update_order = "UV",
        verbose=False, return_costs=False, deterministic=False, seed=0, hals_inner_tol=1e-8, scale_init=True):
    """
    ======================================
    Nonnegative Matrix Factorization (NMF)
    ======================================

    Factorization of a matrix M in two nonnegative matrices U and V,
    such that the product UV approximates M.
    If M is of size m*n, U and V are respectively of size m*r and r*n,
    r being the rank of the decomposition (parameter)
    Typically, this method is used as a dimensionality reduction technique,
    or for source separation.

    The objective function is:

        d(M - UV)_{\beta}
        + sparsity_coefficients[0] * (\sum\limits_{j = 0}^{r}||U[:,k]||_1)
        + sparsity_coefficients[1] * (\sum\limits_{j = 0}^{r}||V[k,:]||_1)

    With:

        d(A)_{\beta} the elementwise $\beta$-divergence,
        ||a||_1 = \sum_{i} abs(a_{i}) (Elementwise L1 norm)

    The objective function is minimized by fixing alternatively
    one of both factors U and V and optimizing on the other one.
    More precisely, the chosen optimization algorithm is the HALS [1],
    which updates each factor columnwise, fixing every other columns,
    each subproblem being reduced to a Nonnegative Least Squares problem 
    if the update_rule is "hals",
    or by using the Multiplicative Update [4,5] on each factor
    if the update_rule is "mu".
    The MU is minimizes the $\beta$-divergence,
    whereas the HALS minimizes the Frobenius norm only.

    Parameters
    ----------
    data: nonnegative array
        The matrix M, which is factorized
    rank: integer
        The rank of the decomposition
    init: "random" | "nndsvd" | "custom" |
        - If set to random:
            Initialize with random factors of the correct size.
            The randomization is the uniform distribution in [0,1),
            which is the default from numpy random.
        - If set to nnsvd:
            Corresponds to a Nonnegative Double Singular Value Decomposition
            (NNDSVD) initialization, which is a data based initialization,
            designed for NMF. See [2] for details.
            This NNDSVD is implemented in the nn_fac.utils.initialize_factors module, based on the nimfa implementation [3].
        - If set to custom:
            U_0 and V_0 (see below) will be used for the initialization
        Default: random
    U_0: None or array of nonnegative floats
        A custom initialization of U, used only in "custom" init mode.
        Default: None
    V_0: None or array of nonnegative floats
        A custom initialization of V, used only in "custom" init mode.
        Default: None
    n_iter_max: integer
        The maximal number of iteration before stopping the algorithm
        Default: 100
    n_stepU: integer
        The maximal number of iteration in the HALS update for the U matrix if the update rule is HALS.
        Default: 100
    n_stepV: integer
        The maximal number of iteration in the HALS update for the V matrix if the update rule is HALS.
        Default: 100
    tol: float
        Threshold on the improvement in cost function value.
        Between two succesive iterations, if the difference between 
        both cost function values is below this threshold, the algorithm stops.
        Default: 1e-8
    update_rule: string "hals" | "hals_acc" | "mu"
        The chosen update rule.
        HALS ("hals") performs optimization with the euclidean norm without
        time-based acceleration.
        Accelerated HALS ("hals_acc") uses the same update rule with a
        timing heuristic to allow more inner iterations when precomputation
        is relatively expensive.
        MU ("mu") performs the optimization using the $\beta$-divergence loss, 
        which generalizes the Euclidean norm, and the Kullback-Leibler and 
        Itakura-Saito divergences.
        The chosen beta-divergence is specified with the parameter `beta`.
        Default: "hals"
    beta: float
        The beta parameter for the beta-divergence.
        2 - Euclidean norm
        1 - Kullback-Leibler divergence
        0 - Itakura-Saito divergence
        Default: 2
    sparsity_coefficients: List of float (two)
        The sparsity coefficients on U and V respectively.
        If set to None, the algorithm is computed without sparsity
        Default: [None, None],
    fixed_modes: List of integers (between 0 and 2)
        Has to be set not to update a factor, 0 and 1 for U and V respectively
        Default: [False, False]
    normalize: List of boolean (two)
        Indicates whether the factors need to be normalized or not.
        The normalization is a l_1 normalization on each of the rank components
        (columnwise for U, linewise for V)
        Default: [False, False]
    update_order: string "UV" | "VU" | "WH" | "HW"
        The order in which the factors are updated.
        Default: "UV"
    hals_inner_tol: float
        Stopping criterion of the inner NNLS solvers of HALS (absolute, on the cumulative squared update of the factor).
        Set it to 0 to always run the n_stepU / n_stepV steps.
        Default: 1e-8
    scale_init: boolean
        For a non-custom initialisation : normalizes the factors to normalize and rescales the other one so that ||U_0 V_0|| = ||data||
        (see normalize_wh.scale_init). Avoids dead components when a random initialisation is far from the scale of the data.
        Default: True
    verbose: boolean
        Indicates whether the algorithm prints the successive
        normalized cost function values or not
        Default: False
    return_costs: boolean
        Indicates whether the algorithm should return all normalized cost function 
        values and computation time of each iteration or not
        Default: False
    deterministic: boolean
        Whether or not the NMF should be computed determinstically (True) or not (False).
        In details, the determinisitc condition covers the initialization 
        and the acceleration condition which is based on timing (and hence not deteministic).
        Default: False
    seed: integer
        The seed for the random number generator, used for the initialization
        and the acceleration condition.
        Default: 0

    Returns
    -------
    U, V: numpy arrays
        Factors of the NMF
    cost_fct_vals: list
        A list of the normalized cost function values, for every iteration of the algorithm.
    toc: list
        A list with accumulated time for every iterations

    Example
    -------
    >>> import numpy as np
    >>> from nn_fac import nmf
    >>> rank = 5
    >>> U_lines = 100
    >>> V_col = 125
    >>> U_0 = np.random.rand(U_lines, rank)
    >>> V_0 = np.random.rand(rank, V_col)
    >>> M = U_0@V_0
    >>> U, V = nmf.nmf(M, rank, init = "random", n_iter_max = 500, tol = 1e-8,
               sparsity_coefficients = [None, None], fixed_modes = [], normalize = [False, False],
               verbose=True, return_costs = False)

    References
    ----------
    [1]: N. Gillis and F. Glineur, Accelerated Multiplicative Updates and
    Hierarchical ALS Algorithms for Nonnegative Matrix Factorization,
    Neural Computation 24 (4): 1085-1105, 2012.

    [2]: C. Boutsidis and E. Gallopoulos. "SVD based
    initialization: A head start for nonnegative matrix factorization,"
    Pattern Recognition 41.4 (2008), pp. 1350{1362.

    [3]: B. Zupan et al. "Nimfa: A python library for nonnegative matrix
    factorization", Journal of Machine Learning Research 13.Mar (2012),
    pp. 849{853.
    
    [4] Févotte, C., & Idier, J. (2011). 
    Algorithms for nonnegative matrix factorization with the β-divergence. 
    Neural computation, 23(9), 2421-2456.
    
    [5] Lee, D. D., & Seung, H. S. (1999). 
    Learning the parts of objects by non-negative matrix factorization.
    Nature, 401(6755), 788-791.
    """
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

    return compute_nmf(data, rank, U_0, V_0, n_iter_max=n_iter_max, n_stepU=n_stepU, n_stepV=n_stepV, tol=tol,
                       update_rule = update_rule, beta = beta,
                       sparsity_coefficients = sparsity_coefficients, fixed_modes = fixed_modes, normalize = normalize,
                       update_order = update_order,
                       verbose=verbose, return_costs=return_costs, deterministic=deterministic, hals_inner_tol=hals_inner_tol)

# Author : Jeremy Cohen, modified by Axel Marmoret
def compute_nmf(data, rank, U_in, V_in, n_iter_max=100, n_stepU=100, n_stepV=100, tol=1e-8,
                update_rule = "hals", beta = 2,
                sparsity_coefficients = [None, None], fixed_modes = [False, False], normalize = [False, False],
                update_order = "UV",
                verbose=False, return_costs=False, deterministic=False, hals_inner_tol=1e-8):
    """
    Computation of a Nonnegative matrix factorization via
    hierarchical alternating least squares (HALS) [1],
    or Multiplicative Update (MU) [2],
    with U_in and V_in as initialization.

    Parameters
    ----------
    data: nonnegative array
        The matrix M, which is factorized, of size m*n
    rank: integer
        The rank of the decomposition
    U_in: array of floats
        Initial U factor, of size m*r
    V_in: array of floats
        Initial V factor, of size r*n
    n_iter_max: integer
        The maximal number of iteration before stopping the algorithm
        Default: 100
    n_stepU: integer
        The maximal number of iteration in the HALS update for the U matrix if the update rule is HALS.
        Default: 100
    n_stepV: integer
        The maximal number of iteration in the HALS update for the V matrix if the update rule is HALS.
        Default: 100
    tol: float
        Threshold on the improvement in cost function value.
        Between two iterations, if the difference between 
        both cost function values is below this threshold, the algorithm stops.
        Default: 1e-8
    update_rule: string "hals" | "hals_acc" | "mu"
        The chosen update rule.
        HALS performs optimization with the euclidean norm,
        MU performs the optimization using the $\beta$-divergence loss, 
        which generalizes the Euclidean norm, and the Kullback-Leibler and 
        Itakura-Saito divergences.
        The chosen beta-divergence is specified with the parameter `beta`.
        Default: "hals"
    beta: float
        The beta parameter for the beta-divergence.
        2 - Euclidean norm
        1 - Kullback-Leibler divergence
        0 - Itakura-Saito divergence
        Default: 2
    sparsity_coefficients: List of float (two)
        The sparsity coefficients on U and V respectively.
        If set to None, the algorithm is computed without sparsity
        Default: [None, None],
    fixed_modes: List of integers (between 0 and 2)
        Has to be set not to update a factor, 0 and 1 for U and V respectively
        Default: []
    normalize: List of boolean (two)
        Indicates whether the factors need to be normalized or not.
        The normalization is a l_1 normalization on each of the rank components
        (columnwise for U, linewise for V)
        Default: [False, False]
    update_order: string "UV" | "VU" | "WH" | "HW"
        The order in which the factors are updated.
        Default: "UV"
    verbose: boolean
        Indicates whether the algorithm prints the successive
        normalized cost function values or not
        Default: False
    return_costs: boolean
        Indicates whether the algorithm should return all normalized cost function 
        values and computation time of each iteration or not
        Default: False
    deterministic: boolean
        Whether or not the NMF should be computed determinstically (True) or not (False).
        In details, the determinisitc condition covers the initialization 
        and the acceleration condition which is based on timing (and hence not deteministic).
        Default: False
    seed: integer
        The seed for the random number generator, used for the initialization
        and the acceleration condition.
        Default: 0

    Returns
    -------
    U, V: numpy arrays
        Factors of the NMF
    cost_fct_vals: list
        A list of the normalized cost function values, for every iteration of the algorithm.
    toc: list
        A list with accumulated time at each iterations

    References
    ----------
    [1]: N. Gillis and F. Glineur, Accelerated Multiplicative Updates and
    Hierarchical ALS Algorithms for Nonnegative Matrix Factorization,
    Neural Computation 24 (4): 1085-1105, 2012.
    
    [2] Févotte, C., & Idier, J. (2011). 
    Algorithms for nonnegative matrix factorization with the β-divergence. 
    Neural computation, 23(9), 2421-2456.
    """
    # initialisation
    U = tl.copy(U_in)
    V = tl.copy(V_in)
    cost_fct_vals = []
    norm_data = tl.norm(data)
    tic = time.time()
    toc = []

    if sparsity_coefficients == None:
        sparsity_coefficients = [None, None]
    if fixed_modes == None or fixed_modes == []:
        fixed_modes = [False, False]
    if normalize == None or normalize == False:
        normalize = [False, False]

    for iteration in range(n_iter_max):

        # One pass of least squares on each updated mode
        U, V, cost = one_nmf_step(data, rank, U, V, n_stepU, n_stepV, norm_data, update_rule, beta,
                                  sparsity_coefficients, fixed_modes, normalize, deterministic, update_order, hals_inner_tol)

        toc.append(time.time() - tic)

        cost_fct_vals.append(float(cost)) # python float: avoids keeping 0-d (GPU) tensors in the list

        if verbose:
            if iteration == 0:
                print('Normalized cost function value={}'.format(cost))
            else:
                if cost_fct_vals[-2] - cost_fct_vals[-1] > 0:
                    print('Normalized cost function value={}, variation={}.'.format(
                            cost_fct_vals[-1], cost_fct_vals[-2] - cost_fct_vals[-1]))
                else:
                    # print in red when the reconstruction error is negative (shouldn't happen)
                    print('\033[91m' + 'Normalized cost function value={}, variation={}.'.format(
                            cost_fct_vals[-1], cost_fct_vals[-2] - cost_fct_vals[-1]) + '\033[0m')

        if iteration > 0 and abs(cost_fct_vals[-2] - cost_fct_vals[-1]) < tol:
            # Stop condition: relative error between last two iterations < tol
            if verbose:
                print('Converged in {} iterations.'.format(iteration))
            break

    if return_costs:
        return tl.tensor(U), tl.tensor(V), cost_fct_vals, toc
    else:
        return tl.tensor(U), tl.tensor(V)


def one_nmf_step(data, rank, U_in, V_in, n_stepU, n_stepV, norm_data, update_rule, beta,
                 sparsity_coefficients, fixed_modes, normalize, deterministic, update_order, hals_inner_tol=1e-8):
    """
    One pass of updates for each factor in NMF
    Update the factors by solving a nonnegative least squares problem per mode
    if the update_rule is "hals",
    or by using the Multiplicative Update on each factor
    if the update_rule is "mu".

    Parameters
    ----------
    data: nonnegative array
        The matrix M, which is factorized, of size m*n
    rank: integer
        The rank of the decomposition
    U_in: array of floats
        Initial U factor, of size m*r
    V_in: array of floats
        Initial V factor, of size r*n
    n_stepU: integer
        The maximal number of iteration in the HALS update for the U matrix if the update rule is HALS.
    n_stepV: integer
        The maximal number of iteration in the HALS update for the V matrix if the update rule is HALS.
    norm_data: float
        The Frobenius norm of the input matrix (data)
    update_rule: string "hals" | "hals_acc" | "mu"
        The chosen update rule.
        HALS performs optimization with the euclidean norm,
        MU performs the optimization using the $\beta$-divergence loss, 
        which generalizes the Euclidean norm, and the Kullback-Leibler and 
        Itakura-Saito divergences.
        The chosen beta-divergence is specified with the parameter `beta`.
    beta: float
        The beta parameter for the beta-divergence.
        2 - Euclidean norm
        1 - Kullback-Leibler divergence
        0 - Itakura-Saito divergence
    sparsity_coefficients: List of float (two)
        The sparsity coefficients on U and V respectively.
        If set to None, the algorithm is computed without sparsity
    fixed_modes: List of integers (between 0 and 2)
        Has to be set not to update a factor, 0 and 1 for U and V respectively
    normalize: List of boolean (two)
        A boolean whereas the factors need to be normalized.
        The normalization is a l_1 normalization on each of the rank components
        (columnwise for U, linewise for V)
    deterministic: boolean
        Whether or not the NMF should be computed determinstically (True) or not (False).
        In details, the determinisitc condition covers the initialization 
        and the acceleration condition which is based on timing (and hence not deteministic).

    Returns
    -------
    U, V: numpy arrays
        Factors of the NMF
    cost_fct_val:
        The value of the cost function at this step,
        normalized by the squared norm of the original matrix.
    """
    # Validate the update rule.
    # "hals" and "hals_acc" both minimise the Frobenius norm (beta=2 only);
    # "mu" uses the beta-divergence and supports arbitrary beta.
    if update_rule not in ["hals", "hals_acc", "mu"]:
        raise err.InvalidArgumentValue(f"Invalid update rule: {update_rule}") from None
    if update_rule in ["hals", "hals_acc"] and beta != 2:
        raise err.InvalidArgumentValue(f"The hals is only valid for the frobenius norm, corresponding to the beta divergence with beta = 2. Here, beta was set to {beta}. To compute NMF with this value of beta, please use the mu update_rule.") from None

    if len(sparsity_coefficients) != 2:
        raise ValueError("NMF needs 2 sparsity coefficients to be performed")

    # Copy
    U = tl.copy(U_in)
    V = tl.copy(V_in)

    def U_update(data, U, V, n_iter, update_rule, beta, sparsity_coefficients, normalize, deterministic):
        match update_rule:
            case "hals":
                tmp_U = nnls.switch_alternate_hals(data, U, V, "U", maxiter=n_iter, sparsity_coefficient = sparsity_coefficients[0], normalize = normalize[0], nonzero = False, hals_inner_tol=hals_inner_tol)

            case "hals_acc":
                # switch_alternate_hals_acc already returns the updated factor directly
                # (not a tuple), so no indexing is needed.
                # U_in is used as the warm-start initialisation for the NNLS inner solver.
                tmp_U = nnls.switch_alternate_hals_acc(data, U_in, V, "U", maxiter=n_iter, alpha=0.5, delta=0.01,
                                            sparsity_coefficient = sparsity_coefficients[0], normalize = normalize[0], nonzero=False,
                                            deterministic = deterministic)
            
            case "mu":
                tmp_U = mu.switch_alternate_mu(data, U, V, beta, "U", normalize = normalize[0]) #mu.mu_betadivmin(U, V, data, beta)

            case _:
                raise err.InvalidArgumentValue(f"Invalid update rule: {update_rule}") from None

        return tmp_U

    def V_update(data, U, V, n_iter, update_rule, beta, sparsity_coefficients, normalize, deterministic):
        match update_rule:
            case "hals":
                # sparsity and normalize index 1 corresponds to V (index 0 is for U)
                tmp_V = nnls.switch_alternate_hals(data, U, V, "V", maxiter=n_iter, sparsity_coefficient = sparsity_coefficients[1], normalize = normalize[1], nonzero = False, hals_inner_tol=hals_inner_tol)

            case "hals_acc":
                # U is the *current* fixed factor (possibly updated earlier this step);
                # using U_in here would silently apply a stale factor.
                tmp_V = nnls.switch_alternate_hals_acc(data, U, V, "V", maxiter=n_iter, alpha=0.5, delta=0.01,
                                            sparsity_coefficient = sparsity_coefficients[1], normalize = normalize[1], nonzero=False,
                                            deterministic = deterministic)
            
            case "mu":
                tmp_V = mu.switch_alternate_mu(data, U, V, beta, "V", normalize = normalize[1])

            case _:
                raise err.InvalidArgumentValue(f"Invalid update rule: {update_rule}") from None

        return tmp_V

    if fixed_modes[0] and fixed_modes[1]:
        raise err.InvalidArgumentValue("Both factors are fixed, nothing to update.")
    
    elif fixed_modes[0]:
        # Only update V
        V = V_update(data, U, V, n_stepV, update_rule, beta, sparsity_coefficients, normalize, deterministic)

    elif fixed_modes[1]:
        # Only update U
        U = U_update(data, U, V, n_stepU, update_rule, beta, sparsity_coefficients, normalize, deterministic)

    else: # None of the factors are fixed, update both U and V
        match update_order:
            case "UV" | "WH":
                # U update
                U = U_update(data, U, V, n_stepU, update_rule, beta, sparsity_coefficients, normalize, deterministic)

                # V update
                V = V_update(data, U, V, n_stepV, update_rule, beta, sparsity_coefficients, normalize, deterministic)

            case "VU" | "HW":
                # V update
                V = V_update(data, U, V, n_stepV, update_rule, beta, sparsity_coefficients, normalize, deterministic)
            
                # U update
                U = U_update(data, U, V, n_stepU, update_rule, beta, sparsity_coefficients, normalize, deterministic)

            case _:
                raise err.InvalidArgumentValue(f"Invalid update order: {update_order}. Should be 'UV', 'VU', 'WH', or 'HW'") from None

    # Replace None sparsity entries with 0 for cost computation
    sparsity_coefficients = [0 if coeff is None else coeff for coeff in sparsity_coefficients]
    
    if update_rule in ["hals", "hals_acc"]:  # Both HALS variants minimise the Frobenius norm
        cost = tl.norm(data-tl.dot(U,V), order=2) ** 2 + 2 * (sparsity_coefficients[0] * tl.norm(U, order=1) + sparsity_coefficients[1] * tl.norm(V, order=1))
    
    elif update_rule == "mu":
        cost = beta_div.beta_divergence(data, tl.dot(U,V), beta)

    #cost = cost/(norm_data**2)
    return U, V, cost

if __name__ == "__main__":
    import numpy as np
    np.random.seed(42)
    m, n, rank = 100, 200, 5
    W_0, H_0 = np.random.rand(m, rank), np.random.rand(rank, n) # Example input matrices
    data = W_0@H_0 + 1e-2*np.random.rand(m,n)  # Example input matrix
    
    W, H = nmf(data, rank, beta = 2, update_rule = "hals", n_iter_max = 100, init="random", verbose = True)
    W, H = nmf(data, rank, beta = 2, update_rule = "hals", n_iter_max = 100, init = "nndsvd",verbose = True)

    W, H = nmf(data, rank, beta = 1, update_rule = "mu", n_iter_max = 100, init="random", verbose = True)
    W, H = nmf(data, rank, beta = 1, update_rule = "mu", n_iter_max = 100, init = "nndsvd",verbose = True)

    W, H = nmf(data, rank, beta = 0, update_rule = "mu", n_iter_max = 100, init="random", verbose = True)
    W, H = nmf(data, rank, beta = 0, update_rule = "mu", n_iter_max = 100, init = "nndsvd",verbose = True)
