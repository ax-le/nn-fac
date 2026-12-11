import numpy as np
import tensorly as tl
import random
import time
from tqdm import tqdm
import nn_fac.nmf as nnfacnmf
import nn_fac.utils.normalize_wh as normalize_wh

def parafac2_nmf(Xs, rank, betas, update_rules, n_iters, n_stepW=100, n_stepH=100, Ws_init=None, n_tr_epoch=100, n_te_epoch=30,
                verbose=False, update_order="WH", sparsity_coefficients=[0.0, 0.0], fixed_modes=[0,0], normalize=[True, False], i_rec=0,
                randomize_ord=True, conc_mode3=False, deterministic=True, return_errors=False, hals_inner_tol=1e-8, seed=0):
    """
    Obtaining a PARAFAC2 like decomposition X_i ~ W_i H by cascading the shared activation matrix H through multiple NMFs,
    one for each representation X_i.

    Training : during n_tr_epoch epochs, every representation i (in a random order if randomize_ord) is visited once, and an NMF
    X_i ~ W_i H is computed for n_iters iterations, H being initialised with the H of the previous NMF (random at the first one)
    and W_i with Ws_init[i] (random if Ws_init is None) at every visit.
    Inference : H being fixed, every W_i is re-estimated with n_te_epoch iterations.

    Xs : list of matrices X_i (frequencies x time), all sharing the same number of time frames.
    betas, update_rules, n_iters : value used for every representation, or list of values (one per representation).
    sparsity_coefficients, fixed_modes : [for the W_i, for H].
    normalize : [for the W_i, for H]. The dictionnary normalization (normalize[0]) is only applied to W_{i_rec} :
        H then has the scale of the representation i_rec, and the other W_i are free to absorb the scale of their representation.
        With conc_mode3, the training uses a single stacked dictionnary [W_1; ...; W_n] which is then normalized as a whole ;
        the scale of its block W_{i_rec} is transferred to H after the training, and only W_{i_rec} is normalized during the inference.
    i_rec : index of the representation whose dictionnary is normalized (the one used for the transcription).
    seed : seed of the random initialisations when deterministic (each nmf call reseeds the global generators with it, so the visit
        order given by random.shuffle is the same at every epoch).
    Every initial factor is put at the scale of the data (see normalize_wh.scale_init) : the first H is rescaled so that ||W_0 H_0|| = ||X||,
    and the W_i (drawn or given by Ws_init) are l1-normalized if they are normalized, rescaled so that ||W_0 H|| = ||X|| otherwise.
    hals_inner_tol : stopping criterion of the inner NNLS solvers of HALS (0 to always run n_stepW / n_stepH steps).
    return_errors : if True, also returns a dict of costs (reconstruction + sparsity penalty, not normalized) :
        errors["train"][i] : costs of the NMFs on the representation i during the cascade (n_iters values per epoch),
        errors["test"][i] : costs of the NMF on the representation i during the inference of W_i (one value per iteration).

    Returns : Ws (list of W_i), H, t (computation time) [, errors]
    """
    n_reps = len(Xs)
    if not 0 <= i_rec < n_reps:
        raise ValueError(f"i_rec must be the index of one of the {n_reps} representations, got {i_rec}.")
    if Ws_init is not None and len(Ws_init) != n_reps:
        raise ValueError(f"Ws_init must contain as many matrices as Xs ({n_reps}), got {len(Ws_init)}.")

    if type(betas) == int:
        betas = [betas for _ in range(n_reps)]
    if type(update_rules) == str:
        update_rules = [update_rules for _ in range(n_reps)]
    if type(n_iters) == int:
        n_iters = [n_iters for _ in range(n_reps)]

    def normalize_rep(i):
        return [normalize[0] and i == i_rec, normalize[1]]

    if conc_mode3:
        # A single NMF of the representations stacked along the frequencies : [X_1; ...; X_n] ~ [W_1; ...; W_n] H
        X_train = [tl.concatenate(Xs, axis=0)]
        Ws_train_init = None if Ws_init is None else [tl.concatenate(Ws_init, axis=0)]
        betas_train, rules_train, iters_train = betas[:1], update_rules[:1], n_iters[:1]
        normalize_train = [list(normalize)]
    else:
        X_train = Xs
        Ws_train_init = Ws_init
        betas_train, rules_train, iters_train = betas, update_rules, n_iters
        normalize_train = [normalize_rep(i) for i in range(n_reps)]
    n_train = len(X_train)

    def scaled_W_0(X, W_0, H, norm):
        # W_0 at the scale of the data, H being fixed (H is not modified)
        if norm[0]:
            return normalize_wh.l1_normalize(W_0, axis=0)
        return normalize_wh.scale_init(X, W_0, tl.copy(H), [False, True])[0]

    # ---------- Training : cascade of H through the NMFs X_i ~ W_i H ----------
    t = time.time()
    if deterministic:
        random.seed(seed)
        np.random.seed(seed)  # first random inits (each nmf call then reseeds with seed)
    train_costs = [[] for _ in range(n_train)]
    H = None

    for epoch in tqdm(range(n_tr_epoch)):
        order = list(range(n_train))
        if randomize_ord:
            random.shuffle(order)

        for i in order:
            X = X_train[i]
            if Ws_train_init is None:
                W_0 = tl.tensor(np.random.rand(tl.shape(X)[0], rank) + 1e-12, **tl.context(X))
            else:
                W_0 = tl.copy(tl.tensor(Ws_train_init[i], **tl.context(X)))
            if H is None:
                H_0 = tl.tensor(np.random.rand(rank, tl.shape(X)[1]) + 1e-12, **tl.context(X))
                W_0, H_0 = normalize_wh.scale_init(X, W_0, H_0, normalize_train[i])
            else:
                H_0 = tl.copy(H)
                W_0 = scaled_W_0(X, W_0, H_0, normalize_train[i])

            W, H, c, _ = nnfacnmf.nmf(X, rank, init="custom", U_0=W_0, V_0=H_0, n_iter_max=iters_train[i], n_stepU=n_stepW, n_stepV=n_stepH, tol=1e-6,
                                      update_rule=rules_train[i], beta=betas_train[i], sparsity_coefficients=sparsity_coefficients, fixed_modes=fixed_modes,
                                      normalize=normalize_train[i], update_order=update_order, verbose=verbose, return_costs=True, deterministic=deterministic, seed=seed,
                                      hals_inner_tol=hals_inner_tol)
            train_costs[i] += list(c)

    if conc_mode3 and normalize[0]:
        # H has the scale of the stacked dictionnary : the scale of the block W_{i_rec} is transferred to H (W H unchanged),
        # so that H is consistent with a normalized W_{i_rec} in the inference
        start = sum(tl.shape(X)[0] for X in Xs[:i_rec])
        scales = tl.sum(W[start:start + tl.shape(Xs[i_rec])[0], :], axis=0)
        scales = tl.where(scales == 0, tl.ones(tl.shape(scales), **tl.context(scales)), scales)
        H = H * tl.reshape(scales, (-1, 1))

    # ---------- Inference : H fixed, W_i re-estimated for every representation ----------
    Ws = []
    test_costs = []
    for i in range(n_reps):
        X = Xs[i]
        if Ws_init is None:
            W_0 = tl.tensor(np.random.rand(tl.shape(X)[0], rank) + 1e-12, **tl.context(X))
        else:
            W_0 = tl.copy(tl.tensor(Ws_init[i], **tl.context(X)))
        W_0 = scaled_W_0(X, W_0, H, normalize_rep(i))

        W, _, c, _ = nnfacnmf.nmf(X, rank, init="custom", U_0=W_0, V_0=H, n_iter_max=n_te_epoch, n_stepU=n_stepW, update_rule=update_rules[i], beta=betas[i],
                                  sparsity_coefficients=[sparsity_coefficients[0], 0.0], fixed_modes=[0, 1], normalize=normalize_rep(i),
                                  verbose=verbose, return_costs=True, deterministic=deterministic, seed=seed, hals_inner_tol=hals_inner_tol)
        Ws.append(W)
        test_costs.append(c)

    t = time.time() - t

    if return_errors:
        return Ws, H, t, {"train": train_costs, "test": test_costs}
    return Ws, H, t
