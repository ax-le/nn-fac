import nn_fac.nmf as nnfacnmf
import nn_fac.hnmf as nnfachnmf
import matcouply as mc
import numpy as np
import tensorly as tl
from tqdm import tqdm
import random
import time
import random

"""
Cascade algorithms, for now implemented for NMF and HNMF. Learns representations matrices W, or S and A over a list of data matrices (_training), enabling for
an inference phase (_testing) where an H matrix is optimized for every data seen while keeping W or SA fixed from the learning procedure. The testing procedure
is shared for both NMF and HNMF traing procedures since the dictionnary W or S(E°A) is fixed either way.
"""

""" ----------TRAINING PROCEDURES---------- """

def nmf_cascade_training(Xs, rank, betas, update_rules, n_iters, n_stepW=100, n_stepH=100, W_init=0, n_epoch=100, 
                verbose=False, return_costs=False, update_order="HW", sparsity_coefficients=[0.0, 0.0], fixed_modes=[0,0], normalize=[True, False], randomize_ord=True, deterministic=True, H_inits=None):
    """
    Parameters :
    ------------
        Xs : a list of arrays for the successive spectrograms.
        rank : int for the rank in nmf computations.
        betas : list of beta values for the beta divergences used to compute the successive nmfs. If given a single beta : same is applied for all nmfs.
        update_rules : list of strings for successive update rules used. If given a single rule : same is applied for all nmfs.
        n_iters : list of int for successive number of iterations in nmf computation. If given a single value : same is applied for all nmfs.
        n_stepW, n_stepH : ints for the numbers of steps in HALS updates if the update rule used is HALS.
        W_init : Either 0 if W is initialised randomly, or a starting note dictionnary.
        n_epoch : int for the number of epoch of the learning phase for W.
        verbose : boolean used to indicate if the details of the nmfs computations are shown or not.
        return_costs : boolean indicating if the costs of reconstruction from the successive NMFs are returned.
        update_order : string indicating the update order of the matrices W and H at each iteration of the NMF.
        sparsity_coefficients : The sparsity coefficients for the different matrices updated through the NMFs.
        fixed_modes : List of ints indicating which matrices are updated or not throughout the NMFs.
        normalize : List of booleans indicating if the matrices are normalized or not during the NMFs.
        randomize_ord : boolean indicating if the order in which the spectrograms are viewed in the training phase is randomized or not.
        deterministic : boolean indicating if the nmfs are deterministics or not.
        H_inits : Either None if the H matrices are initialised randomly, or a list of arrays (one per element of Xs, same order)
            used as initialisations of H for the corresponding spectrogram. Each H_inits[step] must have shape (rank, Xs[step].shape[1]).
    
    Returns :
    ---------
        Ws,Hs : list of arrays such that np.dot(Wi,Hi) approximates Vi. Ws[-1] contains the final notes dictionnary shaped through multiple spectrograms. 
        t : float indicating the time of the learning phase.
    """
    n_nmf = len(Xs)
    Ws = []
    Hs = []
    Deltas = []

    if type(betas) == int:
        betas = [betas for _ in range(n_nmf)] 
    if type(update_rules) == str:
        update_rules = [update_rules for _ in range(n_nmf)] 
    if type(n_iters) == int:
        n_iters = [n_iters for _ in range(n_nmf)] 

    if H_inits is not None and len(H_inits) != n_nmf:
        raise ValueError(f"H_inits must contain as many matrices as Xs ({n_nmf}), got {len(H_inits)}.")

    t = time.time()
    costs = [[] for _ in range(n_nmf)]

    for epoch in tqdm(range(1, n_epoch+1)):
        ind = range(n_nmf)
        if randomize_ord:
            ind = [i for i in range(n_nmf)]
            random.shuffle(ind)
        
        for step in tqdm(ind):
            X = Xs[step]
            if H_inits is None:
                Hinit = tl.tensor(np.random.rand(rank, len(X[0,:])) + 1e-12, **tl.context(X))
            else:
                Hinit = tl.copy(tl.tensor(H_inits[step], **tl.context(X)))
            if Ws == []:
                if type(W_init) is int:
                    Winit = tl.tensor(np.random.rand(len(X[:,0]), rank) + 1e-12, **tl.context(X))
                else :
                    Winit = tl.copy(W_init)
            else:
                Winit = tl.copy(Ws[-1])

            if return_costs:
                W, H, c, _ = nnfacnmf.nmf(Xs[step], rank, init="custom", U_0=Winit, V_0=Hinit, n_iter_max=n_iters[step], n_stepU=n_stepW, n_stepV=n_stepH, tol=1e-6, update_rule=update_rules[step],
                                    beta=betas[step], sparsity_coefficients=sparsity_coefficients, fixed_modes=fixed_modes, normalize=normalize, update_order=update_order, verbose=verbose, return_costs=True, deterministic=deterministic)
                costs[step].append(c)
                Ws.append(W)
                Deltas.append(tl.norm(Winit-W))
                Hs.append(H)
            else:
                W, H = nnfacnmf.nmf(Xs[step], rank, init="custom", U_0=Winit, V_0=Hinit, n_iter_max=n_iters[step], n_stepU=n_stepW, n_stepV=n_stepH, tol=1e-6, update_rule=update_rules[step],
                                    beta=betas[step], sparsity_coefficients=sparsity_coefficients, fixed_modes=fixed_modes, normalize=normalize, update_order=update_order, verbose=verbose, return_costs=False, deterministic=deterministic)
                Ws.append(W)
                Hs.append(H)

    t = time.time()-t

    for step in range(n_nmf):
        flat_costs = sum(costs[step], [])
        costs[step] = flat_costs

    if return_costs:
        return Ws, Hs, costs, t
    
    return Ws,Hs,t

def hnmf_cascade_training(Xs, E, rank, betas, update_rules, n_iters, n_stepS=100, n_stepH=100, S_init=0, n_epoch=100, 
                verbose=False, return_costs=False, update_order="HS", sparsity_coefficients=[0.0, 0.0, 0.0], fixed_modes=[1,0,0], normalize=[True, False, False], randomize_ord=True, deterministic=True):
    """
    Parameters :
    ------------
        Xs : a list of arrays for the successive spectrograms.
        E : the harmonic relations matrix used in the HNMF factorization.
        rank : int for the rank in hnmf computations.
        betas : list of beta values for the beta divergences used to compute the successive nmfs. If given a single beta : same is applied for all hnmfs.
        update_rules : list of strings for successive update rules used. If given a single rule : same is applied for all hnmfs.
        n_iters : list of int for successive number of iterations in hnmf computation. If given a single value : same is applied for all hnmfs.
        n_stepS, n_stepH : ints for the numbers of steps in HALS updates if the update rule used is HALS.
        S_init : Either 0 if S is initialised randomly, or a starting fundamentals dictionnary.
        n_epoch : int for the number of epoch of the learning phase for W.
        verbose : boolean used to indicate if the details of the nmfs computations are shown or not.
        return_costs : boolean indicating if the costs of reconstruction from the successive HNMFs are returned.
        update_order : string indicating the update order of the matrices S and H at each iteration of the HNMF.
        sparsity_coefficients : The sparsity coefficients for the different matrices updated through the HNMFs.
        fixed_modes : List of ints indicating which matrices are updated or not throughout the HNMFs.
        normalize : List of booleans indicating if the matrices are normalized or not during the HNMFs.
        randomize_ord : boolean indicating if the order in which the spectrograms are viewed in the training phase is randomized or not.
        deterministic : boolean indicating if the hnmfs are deterministics or not.
    
    Returns :
    ---------
        Ss, Hs, As : list of arrays such that np.dot(np.dot(Si,np.multiply(E,Ai)),Hi) approximates Vi. Ss[-1] contains the final fundamentals dictionnary shaped through multiple spectrograms. 
        t : float indicating the time of the learning phase.
    """
    n_nmf = len(Xs)
    Ss = []
    As = []
    Hs = []
    Deltas = []

    if type(betas) == int:
        betas = [betas for _ in range(n_nmf)] 
    if type(update_rules) == str:
        update_rules = [update_rules for _ in range(n_nmf)] 
    if type(n_iters) == int:
        n_iters = [n_iters for _ in range(n_nmf)] 

    t = time.time()
    costs = [[] for _ in range(n_nmf)]

    for epoch in tqdm(range(1, n_epoch+1)):
        ind = range(n_nmf)
        if randomize_ord:
            ind = [i for i in range(n_nmf)]
            random.shuffle(ind)
        
        for step in tqdm(ind):
            X = Xs[step]
            Hinit = tl.tensor(np.random.rand(rank, len(X[0,:])) + 1e-12, **tl.context(X))
            #TODO : allow to use something else than random for H only, W being derived from past iterations ?
            if Ss == []:
                if type(S_init) is int:
                    Sinit = tl.tensor(np.random.rand(len(X[:,0]), rank) + 1e-12, **tl.context(X))
                else :
                    Sinit = tl.copy(S_init)
                Ainit = tl.ones((rank,rank), **tl.context(X))#np.random.rand(rank,rank) + 1e-12
            else:
                Sinit = tl.copy(Ss[-1])
                Ainit = tl.copy(As[-1])

            if return_costs:
                S, A, H, c, _ = nnfachnmf.hnmf(Xs[step], rank, E, init="custom", S_0=Sinit, A_0=Ainit, V_0=Hinit, n_iter_max=n_iters[step], n_stepS=n_stepS, n_stepV=n_stepH, tol=1e-6, update_rule=update_rules[step],
                                    beta=betas[step], sparsity_coefficients=sparsity_coefficients, fixed_modes=fixed_modes, normalize=normalize, update_order=update_order, verbose=verbose, return_costs=True, deterministic=deterministic)
                costs[step].append(c)
                Ss.append(S)
                As.append(A)
                #Deltas.append(np.linalg.norm(Sinit-S))
                Hs.append(H)
            else:
                S, A, H = nnfachnmf.hnmf(Xs[step], rank, E, init="custom", S_0=Sinit, A_0=Ainit, V_0=Hinit, n_iter_max=n_iters[step], n_stepS=n_stepS, n_stepV=n_stepH, tol=1e-6, update_rule=update_rules[step],
                                    beta=betas[step], sparsity_coefficients=sparsity_coefficients, fixed_modes=fixed_modes, normalize=normalize, update_order=update_order, verbose=verbose, return_costs=False, deterministic=deterministic)
                Ss.append(S)
                As.append(A)
                Hs.append(H)

    t = time.time()-t

    for step in range(n_nmf):
        flat_costs = sum(costs[step], [])
        costs[step] = flat_costs

    if return_costs:
        return Ss, Hs, As, costs, t
    
    return Ss, Hs, As, t

def pf2_nonneg_factors(estimated_cmf, admm_vars):
    """
    Returns the non-negative factors of a PARAFAC2 AO-ADMM decomposition.

    cmf_aoadmm returns the main variables, which are unconstrained least-squares
    solutions and may thus be negative. The constraints only hold on the auxiliary
    variables, which we return instead.
    The indices assume cmf_aoadmm was called with non_negative=True, parafac2=True,
    l2_norm_bound=[x, x, 0] and l1_penalty={2: x} :
        A : [L2Ball(non_negativity)]
        B_is : [Parafac2, L2Ball(non_negativity)]
        C : [L1Penalty(non_negativity)]
    """
    weights, _ = estimated_cmf
    A_aux_list, B_is_aux_list, C_aux_list = admm_vars.auxes

    return weights, (A_aux_list[0], B_is_aux_list[-1], C_aux_list[0])

def pf2_normalize_B_is(B_is):
    """
    Rescales the columns of every B_i to unit l2 norm (feasible for l2_norm_bound=1), zero columns being left as they are.

    In pf2_cascade_training, the auxiliary and dual variables of each AO-ADMM are initialised to zero : with few iterations
    per visit (n_iters=1), the feasibility penalty pulls B_i towards these zero auxiliary variables and the returned B_i
    are shrunk by a factor ~2 at each visit. Without renormalization, the shrinkage compounds geometrically through the
    cascade until B_i A_i underflows (~500 visits), and the C update of AO-ADMM then divides by zero singular values
    (overflow, NaN, then "SVD did not converge"). The scale of the B_i is redundant with C, which is redrawn and rescaled
    to the data at each visit (see pf2_scale_C_init), so this normalization does not change the model.
    """
    normalized = []
    for B_i in B_is:
        norms = tl.norm(B_i, axis=0)
        normalized.append(B_i / tl.where(norms > 0, norms, tl.ones(tl.shape(norms), **tl.context(norms))))
    return normalized

def pf2_scale_C_init(Xs, A, B_is, C, weights=None):
    """
    Rescales C so that the initial reconstruction has the same Frobenius norm as the data :
    sum_i ||B_i diag(a_i) C^T||^2 = sum_i ||X_i||^2.

    AO-ADMM is slow to recover from a badly scaled initialisation : with uniform [0,1) factors, the initial
    reconstruction of a normalized spectrogram is ~1e4 times too large, and the factors are still far from
    converged after 1000 iterations.
    """
    A_w = A if weights is None else A * weights
    rec_sq = sum(tl.norm(tl.dot(B_i * A_w[i], tl.transpose(C))) ** 2 for i, B_i in enumerate(B_is))
    X_sq = sum(tl.norm(X) ** 2 for X in Xs)
    if rec_sq > 0:
        C = C * tl.sqrt(X_sq / rec_sq)
    return C

def pf2_scaled_random_init(Xs, rank, random_state=None):
    """
    Random initialisation of a PARAFAC2 AO-ADMM decomposition at the scale of the data Xs (list of matrices) :
    A = 1, B_i with unit norm columns (feasible for l2_norm_bound=1), C uniform then rescaled with pf2_scale_C_init.
    To be used with cmf_aoadmm(init="custom", A_0=A, B_is_0=B_is, C_0=C, aux_init="zeros", dual_init="zeros") :
    the default random_uniform auxiliary and dual variables would be badly scaled as well.
    """
    random_state = tl.check_random_state(random_state)
    ctx = tl.context(Xs[0])
    A = tl.ones((len(Xs), rank), **ctx)
    B_is = []
    for X in Xs:
        B_i = tl.tensor(random_state.uniform(size=(tl.shape(X)[0], rank)), **ctx)
        B_is.append(B_i / tl.norm(B_i, axis=0))
    C = tl.tensor(random_state.uniform(size=(tl.shape(Xs[0])[1], rank)), **ctx)
    C = pf2_scale_C_init(Xs, A, B_is, C)
    return A, B_is, C

def pf2_cascade_training(Xs, rank, betas, n_iters=1, A_0=0, B_is_0=0, n_epoch=100, C_spar_coeff=0.01, pf2_constr=True,
                        verbose=-5, return_costs=True, randomize_ord=True, deterministic=True):
    """
    Parameters :
    ------------
    Returns :
    ---------
    """
    n_pf2 = len(Xs)
    B_is_s = []
    A_s = []
    C_s = []
    weights_s = []
    if deterministic:
        seed = 0
    else:
        rng = np.random.default_rng()
        seed = rng.bit_generator.seed_seq.entropy

    random_state = tl.check_random_state(seed)
    
    if type(betas) == int:
            betas = [betas for _ in range(n_pf2)] 
    if type(n_iters) == int:
        n_iters = [n_iters for _ in range(n_pf2)] 
    
    t = time.time()
    costs = [[] for _ in range(n_pf2)]

    for epoch in tqdm(range(1, n_epoch+1)):
        ind = range(n_pf2)
        if randomize_ord:
            ind = [i for i in range(n_pf2)]
            random.shuffle(ind)
        
        for step in tqdm(ind):
            X_reps = Xs[step]
            n_reps = len(X_reps)
            C_init = tl.tensor(random_state.uniform(size=(tl.shape(X_reps[0])[1], rank)), **tl.context(X_reps[0]))

            if B_is_s == []:
                # Random init at the scale of the data (A = 1, unit norm columns for B_i), see pf2_scaled_random_init
                A_rand, B_is_rand, _ = pf2_scaled_random_init(X_reps, rank, random_state)
                if type(B_is_0) is int:
                    B_is_init = B_is_rand
                else :
                    B_is_init = [tl.copy(B_is_0[i]) for i in range(n_reps)]
                if type(A_0) is int:
                    A_init = A_rand
                else :
                    A_init = tl.copy(A_0)
                weights_init = None
            else:
                B_is_init = [tl.copy(B_is_s[-1][i]) for i in range(n_reps)]
                A_init = tl.copy(A_s[-1])
                if weights_s[-1] is None:
                    weights_init = None
                else :
                    weights_init = tl.copy(weights_s[-1])
            # C is drawn at each visit : rescaled so that the initial reconstruction matches the norm of the data
            C_init = pf2_scale_C_init(X_reps, A_init, B_is_init, C_init, weights_init)
            if return_costs:
                estimated_cmf, admm_vars, err = mc.decomposition.cmf_aoadmm(
                       X_reps,
                       rank=rank,
                       init="custom",
                       aux_init="zeros",  # random_uniform aux/duals would be badly scaled w.r.t. the data
                       dual_init="zeros",
                       weights_0=weights_init,
                       A_0=A_init,
                       B_is_0=B_is_init,
                       C_0=C_init,
                       n_iter_max=n_iters[step],
                       non_negative=True,  # Constrain all components to be non-negative
                       l1_penalty={2: C_spar_coeff},  # Sparsity on C
                       l2_norm_bound=[1, 1, 0],  # Norm of A and B_i-component vectors less than 1
                       parafac2=pf2_constr,  # Enforce PARAFAC2 constraint
                       #unimodal={1: True},  # Unimodality (one peak) on the B_i component vectors
                       constant_feasibility_penalty=True,  # Must be set to apply l2_norm_penalty (row-penalty) on A. See documentation for more details
                       verbose=verbose,  # Negative verbosity level for minimal (nonzero) printouts
                       random_state=random_state,  # A seed can be given similar to how it's done in TensorLy
                       return_admm_vars=True,
                       return_errors=True
                       )

                est_weights, (est_A, est_B_is, est_C) = pf2_nonneg_factors(estimated_cmf, admm_vars)
                est_B_is = pf2_normalize_B_is(est_B_is)  # avoids the geometric shrinkage of B_i through the cascade
                costs[step] = err
                A_s.append(est_A)
                B_is_s.append(est_B_is)
                C_s.append(est_C)
                weights_s.append(est_weights)
            else:
                estimated_cmf, admm_vars = mc.decomposition.cmf_aoadmm(
                        X_reps,
                        rank=rank,
                        init="custom",
                       aux_init="zeros",  # random_uniform aux/duals would be badly scaled w.r.t. the data
                       dual_init="zeros",
                        weights_0=weights_init,
                        A_0=A_init,
                        B_is_0=B_is_init,
                        C_0=C_init,
                        n_iter_max=n_iters[step],
                        non_negative=True,  # Constrain all components to be non-negative
                        l1_penalty={2: C_spar_coeff},  # Sparsity on C
                        l2_norm_bound=[1, 1, 0],  # Norm of A and B_i-component vectors less than 1
                        parafac2=pf2_constr,  # Enforce PARAFAC2 constraint
                        #unimodal={1: True},  # Unimodality (one peak) on the B_i component vectors
                        constant_feasibility_penalty=True,  # Must be set to apply l2_norm_penalty (row-penalty) on A. See documentation for more details
                        verbose=verbose,  # Negative verbosity level for minimal (nonzero) printouts
                        random_state=random_state,  # A seed can be given similar to how it's done in TensorLy
                        return_admm_vars=True,
                        return_errors=False
                        )

                est_weights, (est_A, est_B_is, est_C) = pf2_nonneg_factors(estimated_cmf, admm_vars)
                est_B_is = pf2_normalize_B_is(est_B_is)  # avoids the geometric shrinkage of B_i through the cascade
                A_s.append(est_A)
                B_is_s.append(est_B_is)
                C_s.append(est_C)
                weights_s.append(est_weights)

    t = time.time()-t

    if return_costs:
        return weights_s, A_s, B_is_s, C_s, costs, t
    
    return weights_s, A_s, B_is_s, C_s, t

def pf2nmf_cascade_training(Xs, rank, betas, update_rules, n_iters=1, W_is_0=0, n_epoch=100, n_tr_epoch=100, n_te_epoch=30, C_spar_coeff=0.01,
                        verbose=False, update_order="WH", randomize_ord=True, conc_mode3=False, deterministic=True, return_errors=False, i_rec=0):
    """
    Cascade of parafac2_nmf over the samples Xs (each sample being a list of representations), the dictionnaries W_i being carried from one sample to the next.
    i_rec : index of the representation whose dictionnary is normalized in parafac2_nmf (the other ones are not normalized).
    Returns :
    ---------
        W_is_s, H_s : the W_i and H of each visit, t [, costs if return_errors]
    """
    # Local import: nn_fac.parafac2_nmf imports this module, a top-level import would be circular.
    from nn_fac.parafac2_nmf import parafac2_nmf

    n_pf2 = len(Xs)
    W_is_s = []
    H_s = []
    if deterministic:
        seed = 0
    else:
        rng = np.random.default_rng()
        seed = rng.bit_generator.seed_seq.entropy

    random_state = tl.check_random_state(seed)
    
    if type(betas) == int:
            betas = [betas for _ in range(n_pf2)] 
    if type(update_rules) == str:
            update_rules = [update_rules for _ in range(n_pf2)] 
    if type(n_iters) == int:
        n_iters = [n_iters for _ in range(n_pf2)] 
    
    t = time.time()
    costs = [[] for _ in range(n_pf2)]

    for epoch in tqdm(range(1, n_epoch+1)):
        ind = range(n_pf2)
        if randomize_ord:
            ind = [i for i in range(n_pf2)]
            random.shuffle(ind)
        
        for step in tqdm(ind):
            X_reps = Xs[step]
            n_reps = len(X_reps)
            C_init = tl.tensor(random_state.uniform(size=(tl.shape(X_reps[0])[1], rank)), **tl.context(X_reps[0]))

            if W_is_s == []:
                if type(W_is_0) is int:
                    W_is_init = [tl.tensor(random_state.uniform(size=(tl.shape(matrix)[0], rank)), **tl.context(matrix)) for matrix in X_reps]
                else :
                    W_is_init = [tl.copy(W_is_0[i]) for i in range(n_reps)]
            else:
                W_is_init = [tl.copy(W_is_s[-1][i]) for i in range(n_reps)]

            W_s, H, _, errs = parafac2_nmf(X_reps, rank, betas[step], update_rules[step], n_iters=n_iters[step], Ws_init = W_is_init, n_tr_epoch = n_tr_epoch, n_te_epoch=n_te_epoch, verbose=verbose,
                    update_order=update_order, sparsity_coefficients=[0.0, C_spar_coeff], conc_mode3=conc_mode3, i_rec=i_rec, deterministic=deterministic, return_errors=True)
            costs[step].append(errs) # costs[step][k] : errors of the k-th visit of the sample step (see parafac2_nmf)

            W_is_s.append(W_s)
            H_s.append(H)

    t = time.time()-t

    if return_errors:
        return W_is_s, H_s, costs, t
    return W_is_s, H_s, t


""" ---------TESTING PROCEDURES---------- """

def nmf_cascade_testing(Xs, W_casc, rank, betas, update_rules, n_iters,  n_stepH=100, Hs_init=None,
                verbose=False, return_costs=False, sparsity_coefficient=0.0, normalize=False, deterministic=True):
    """
    Parameters :
    ------------
        Xs : a list of arrays for the successive spectrograms.
        W_casc : the dictionnay obtained in the training process : Ws[-1] if the nmf_cascade_training procedure was used.
        rank : int for the rank in hnmf computations.
        betas : list of beta values for the beta divergences used to compute the successive nmfs. If given a single beta : same is applied for all nmfs.
        update_rules : list of strings for successive update rules used. If given a single rule : same is applied for all nmfs.
        n_iters : list of int for successive number of iterations in nmf computation. If given a single value : same is applied for all nmfs.
        n_stepH : int for the numbers of steps in HALS updates if the update rule used is HALS.
        Hs_init : The list of H arrays used for nmf initializations. If None, the initializations are random.
        verbose : boolean used to indicate if the details of the nmfs computations are shown or not.
        return_costs : boolean indicating if the costs of reconstruction from the NMFs are returned.
        sparsity_coefficient : the sparsity coefficient for H updates in the NMFs computed.
        normalize : whether or not H matrices are normalized through the NMFs.
        deterministic : boolean indicating if the nmfs are deterministics or not.
    """
    Hs = []
    n_nmf = len(Xs)
    costs = []

    if type(betas) == int:
        betas = [betas for _ in range(n_nmf)] 
    if type(update_rules) == str:
        update_rules = [update_rules for _ in range(n_nmf)] 
    if type(n_iters) == int:
        n_iters = [n_iters for _ in range(n_nmf)] 

    t = time.time()
    for i in tqdm(range(n_nmf)):
        X = Xs[i]

        if Hs_init is None:
            H_0 = tl.random.random_tensor((rank, len(X[0,:])), **tl.context(X)) + 1e-12
        else :
            H_0 = Hs_init[i]

        if return_costs:
            _, H, c, _ = nnfacnmf.nmf(X, rank, init="custom", U_0=W_casc, V_0=H_0, n_iter_max=n_iters[i], n_stepV=n_stepH, update_rule=update_rules[i], beta=betas[i],
                            sparsity_coefficients=[0.0, sparsity_coefficient], fixed_modes=[1,0], normalize=[False, normalize], verbose=verbose, return_costs=True, deterministic=deterministic)
            Hs.append(H)
            costs.append(c)
        else :
            _, H = nnfacnmf.nmf(X, rank, init="custom", U_0=W_casc, V_0=H_0, n_iter_max=n_iters[i], n_stepV=n_stepH, update_rule=update_rules[i], beta=betas[i],
                                        sparsity_coefficients=[0.0, sparsity_coefficient], fixed_modes=[1,0], normalize=[False, normalize], verbose=verbose, return_costs=False, deterministic=deterministic)
            Hs.append(H)

    t = time.time() - t

    if return_costs:
        return Hs, t, costs
    
    return Hs, t