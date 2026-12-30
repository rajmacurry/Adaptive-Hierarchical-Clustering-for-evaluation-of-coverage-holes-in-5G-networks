"""HC-NLDP clustering: natural-neighbour search -> density -> NLDPs -> diameter-capped merge.

The vectorised steps give the same results as a plain loop version, including the tie-breaks that
follow set iteration order.
"""
from collections import defaultdict
from itertools import chain

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from pipeline.core import EARTH_RADIUS_KM

NAN_MAX_R = 100   # cap on the natural-neighbour search rounds


def haversine_km(p1, p2):
    lat1, lon1, lat2, lon2 = map(np.radians, (p1[0], p1[1], p2[0], p2[1]))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def zhu_nan_search(X, max_r=100):
    """Natural-neighbour search (Zhu et al.). The ball tree is fitted once and queried for K neighbours
    at a time (K doubled when round r reaches it), instead of refitting and querying r + 1 neighbours
    every round; the rounds themselves are vectorised. The r-th neighbour of a K-query can differ from
    that of an (r + 1)-query only when it is tied in distance with the (r - 1)-th or (r + 1)-th, so
    those points are re-queried with r + 1 neighbours, exactly as a per-round query would."""
    n = len(X)
    X_rad = np.radians(X)
    nbrs = NearestNeighbors(metric="haversine", algorithm="ball_tree").fit(X_rad)

    def query(k):
        # fetch k+1 neighbours because index 0 is the point itself, plus one to detect ties at k
        dist, idx = nbrs.kneighbors(X_rad, n_neighbors=min(k + 2, n))
        return np.column_stack([dist, np.full(n, np.nan)]), idx

    dist, idx = query(32)
    cols = []                                   # cols[r - 1] = the r-th neighbour of every point
    nb = np.zeros(n, dtype=int)                 # reverse-neighbour counts
    prev_num = n                                # Num(0) = |D|
    r = 1
    hit_max_r = False

    while True:
        if r + 1 >= idx.shape[1] and idx.shape[1] < n:
            dist, idx = query(2 * idx.shape[1])
        # take only the r-th new neighbour each round
        col = idx[:, r].copy()
        tied = np.flatnonzero((dist[:, r] == dist[:, r - 1]) | (dist[:, r] == dist[:, r + 1]))
        if tied.size:
            col[tied] = nbrs.kneighbors(X_rad[tied], n_neighbors=r + 1, return_distance=False)[:, r]
        cols.append(col)
        nb += np.bincount(col, minlength=n)

        cur_num = int(np.sum(nb == 0))
        if cur_num == prev_num:
            break
        prev_num = cur_num
        r += 1
        if r > max_r:
            hit_max_r = True
            break

    lam = r

    # NN(p) = the neighbours of every round, inserted in round order (set iteration order, and hence
    # every downstream tie-break, is the same as adding them one round at a time)
    NN = [set(row) for row in np.column_stack(cols).tolist()]

    # Build mutual NaN sets (Definition 3): j in NaN(i) iff j in NN(i) AND i in NN(j)
    nan_sets = [{j for j in NN[i] if i in NN[j]} for i in range(n)]

    orphans = np.where(np.array([len(s) for s in nan_sets]) == 0)[0]
    return nan_sets, lam, orphans, hit_max_r


def haversine_pairs_km(X, i, j):
    """Haversine distance (km) between X[i] and X[j] for index arrays i, j: haversine_km vectorised,
    bit-identical to it. On a scalar, ** 2 calls pow(); on an array it is x * x, which can differ in
    the last bit, so the squares use float_power (pow() elementwise)."""
    lat1, lon1 = np.radians(X[i, 0]), np.radians(X[i, 1])
    lat2, lon2 = np.radians(X[j, 0]), np.radians(X[j, 1])
    a = (np.float_power(np.sin((lat2 - lat1) / 2.0), 2)
         + np.cos(lat1) * np.cos(lat2) * np.float_power(np.sin((lon2 - lon1) / 2.0), 2))
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def compute_density(X, nan_sets):
    """Density = 1 / mean haversine distance (km) to the point's natural neighbours. Distances are
    computed in one pass; the per-point sums add the neighbours left to right in set order."""
    n = len(X)
    deg = np.array([len(s) for s in nan_sets])
    if deg.max(initial=0) == 0:
        return np.zeros(n)
    nbr = np.zeros((n, deg.max()), dtype=int)
    filled = np.arange(deg.max()) < deg[:, None]
    nbr[filled] = [j for s in nan_sets for j in s]
    dist = np.where(filled, haversine_pairs_km(X, np.arange(n)[:, None], nbr), 0.0)

    s = np.zeros(n)
    for col in dist.T:          # sequential column sum == sum() over each set, padding adds 0.0
        s = s + col
    density = np.zeros(n)
    ok = (deg > 0) & (s > 0)
    density[ok] = deg[ok] / s[ok]
    return density


def find_nldps(nan_sets, density):
    n = len(density)
    nalrep = np.zeros(n, dtype=int)

    for i in range(n):
        if not nan_sets[i]:           # orphan -- its own representative
            nalrep[i] = i
            continue
        cands = list(nan_sets[i]) + [i]
        best = cands[0]
        for c in cands:
            if density[c] > density[best]:
                best = c
        nalrep[i] = best

    # transfer rule: follow until self-pointing
    for i in range(n):
        while nalrep[nalrep[i]] != nalrep[i]:
            nalrep[i] = nalrep[nalrep[i]]

    nldps, sub_labels = np.unique(nalrep, return_inverse=True)
    return nldps, sub_labels.ravel()


def unit_vectors(X):
    """Points (lat/lon degrees) as 3-D unit vectors. The great-circle distance is monotone decreasing
    in the dot product, so the farthest pair of two point sets is the pair with the smallest dot."""
    lat, lon = np.radians(X[:, 0]), np.radians(X[:, 1])
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


DOT_TOL = 1e-12    # dot products within this of the minimum are re-checked with exact haversine
CROSS_BLOCK = 4_000_000   # max entries of one dot-product block in cross_max_km


def cross_max_km(X, U, A, B):
    """Largest haversine distance (km) between a point of A and a point of B. The dot products of the
    unit vectors U (one BLAS product, in blocks) find the candidate farthest pairs; the returned value
    is the exact haversine maximum over those candidates, as when every pair is evaluated."""
    a = np.fromiter(A, int)
    b = np.fromiter(B, int)
    Ub = U[b].T
    step = max(1, CROSS_BLOCK // len(b))
    gmin, cand = np.inf, []
    for s in range(0, len(a), step):
        G = U[a[s:s + step]] @ Ub
        row_min = G.min(axis=1)
        gmin = min(gmin, row_min.min())
        rows = np.flatnonzero(row_min <= gmin + DOT_TOL)
        ir, ib = np.nonzero(G[rows] <= gmin + DOT_TOL)
        cand.append((a[s + rows[ir]], b[ib], G[rows[ir], ib]))
    ia = np.concatenate([c[0] for c in cand])
    ib = np.concatenate([c[1] for c in cand])
    keep = np.concatenate([c[2] for c in cand]) <= gmin + DOT_TOL
    pa = np.radians(X[ia[keep]])
    pb = np.radians(X[ib[keep]])
    dlat = pa[:, 0] - pb[:, 0]
    dlon = pa[:, 1] - pb[:, 1]
    a_ = np.sin(dlat / 2) ** 2 + np.cos(pa[:, 0]) * np.cos(pb[:, 0]) * np.sin(dlon / 2) ** 2
    return float((2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a_, 0, 1)))).max())


def _csr_positions(ptr, rows):
    """Positions in a CSR index array of every entry of `rows`, row by row in the given order."""
    starts, lens = ptr[rows], ptr[rows + 1] - ptr[rows]
    offsets = np.cumsum(lens) - lens
    return np.arange(lens.sum()) - np.repeat(offsets - starts, lens)


def cluster_diameter(X, U, members):
    """Maximum pairwise haversine distance (km) between any two points in members."""
    members = list(members)
    if len(members) < 2:
        return 0.0
    return cross_max_km(X, U, members, members)


def diameter_capped_merge(X, sub_labels, nldps, nan_sets, noise_mask, density, cap_km):
    """Diameter-capped hierarchical merge.
    Phase 1: SSim-driven merge, a pair merged only if the merged diameter <= cap_km.
    Phase 2: unmerged clusters absorbed into the nearest absorbing cluster within cap_km / 2.
    Phase 3: closest NLDP pairs within cap_km / 2 merged; the denser NLDP wins.
    Returns (final_labels, final_nldps, stats); only orphan points get final_labels = -1."""
    n           = len(X)
    U           = unit_vectors(X)
    labels      = sub_labels.copy()
    absorb_km   = cap_km / 2.0

    noise_sub_ids = {int(labels[i]) for i in range(n) if noise_mask[i]}

    members   = {}
    center    = {}
    union_nan = {}
    diameters = {}
    active    = set()     # clusters that can still merge in Phase 1
    oversized = set()     # sub-clusters already wider than cap_km at the start
    merged_ids = set()    # clusters that took part in at least one Phase-1 merge

    for c in range(len(nldps)):
        if c in noise_sub_ids:
            continue
        mem = [int(p) for p in np.where(labels == c)[0] if not noise_mask[p]]
        if not mem:
            continue
        members[c]   = set(mem)
        center[c]    = nldps[c]
        union_nan[c] = {q for p in mem for q in nan_sets[p] if not noise_mask[q]}
        diameters[c] = cluster_diameter(X, U, mem)
        if diameters[c] > cap_km:
            oversized.add(c)
        else:
            active.add(c)

    # -- Phase 1: SSim-driven merge with diameter check --
    # NaN sets as CSR arrays (each row in set iteration order) and `active` as a mask, for nb_ca
    nan_ptr = np.concatenate([[0], np.cumsum([len(s) for s in nan_sets])])
    nan_idx = np.fromiter(chain.from_iterable(nan_sets), int, nan_ptr[-1])
    is_active = np.zeros(len(nldps), dtype=bool)
    is_active[list(active)] = True

    nan_between = defaultdict(int)
    for i in range(n):
        if noise_mask[i] or labels[i] not in active:
            continue
        ci = labels[i]
        for j in nan_sets[i]:
            if j <= i or noise_mask[j]:
                continue
            cj = labels[j]
            if cj != ci and cj in active:
                nan_between[(min(ci, cj), max(ci, cj))] += 1

    neighbor_to_clusters = defaultdict(set)
    for c in active:
        for q in union_nan[c]:
            neighbor_to_clusters[q].add(c)

    candidate_pairs = set(nan_between.keys())
    for q, cset in neighbor_to_clusters.items():
        if len(cset) < 2:
            continue
        cl = sorted(cset)
        for ii in range(len(cl)):
            for jj in range(ii + 1, len(cl)):
                candidate_pairs.add((cl[ii], cl[jj]))

    ssim = {}
    for (a, b) in candidate_pairs:
        nc = nan_between.get((a, b), 0)
        sc = len(union_nan[a] & union_nan[b])
        if nc + sc <= 0:
            continue
        d = haversine_km(X[center[a]], X[center[b]])
        if d > 0:
            ssim[(a, b)] = (nc + sc) / d

    n_merges = 0
    n_rejected = 0
    while ssim:
        x, y = max(ssim, key=ssim.get)
        merged_diam = max(diameters[x], diameters[y], cross_max_km(X, U, members[x], members[y]))
        if merged_diam > cap_km:
            del ssim[(x, y)]            # can never become admissible: clusters only grow
            n_rejected += 1
            continue

        if density[center[y]] > density[center[x]]:
            ca, cb = y, x
        else:
            ca, cb = x, y
        merged_ids.add(ca)
        merged_ids.discard(cb)
        n_merges += 1

        for k in [k for k in ssim if ca in k or cb in k]:
            del ssim[k]

        labels[labels == cb] = ca
        members[ca].update(members[cb])
        for nq in union_nan[cb]:
            neighbor_to_clusters[nq].discard(cb)
            neighbor_to_clusters[nq].add(ca)
        union_nan[ca].update(union_nan[cb])
        active.discard(cb)
        del members[cb], union_nan[cb], diameters[cb]
        diameters[ca] = merged_diam

        is_active[cb] = False

        # nb_ca: NaN links from members of ca to each other active cluster, keyed in order of first
        # occurrence when walking members[ca] and their NaN sets (the order the loop version used)
        mem = np.fromiter(members[ca], int, len(members[ca]))
        q = nan_idx[_csr_positions(nan_ptr, mem)]
        q = q[~noise_mask[q]]
        cq = labels[q]
        cq = cq[(cq != ca) & is_active[cq]]
        keys, first, counts = np.unique(cq, return_index=True, return_counts=True)
        order = np.argsort(first)
        nb_ca = dict(zip(keys[order], counts[order].tolist()))

        candidate_others = set(nb_ca.keys())
        for q in union_nan[ca]:
            candidate_others |= neighbor_to_clusters[q]
        candidate_others.discard(ca)

        for oc in candidate_others:
            if oc not in active:
                continue
            nc = nb_ca.get(oc, 0)
            sc = len(union_nan[ca] & union_nan[oc])
            if nc + sc <= 0:
                continue
            d = haversine_km(X[center[ca]], X[center[oc]])
            if d > 0:
                ssim[(min(ca, oc), max(ca, oc))] = (nc + sc) / d

    # -- Phase 2: Conditional absorption of unmerged clusters --
    absorbers  = (merged_ids | oversized) & set(members)
    unmerged   = set(members) - absorbers
    n_unmerged = len(unmerged)
    n_absorbed = 0
    kept       = set(absorbers)

    absorber_list = sorted(absorbers)
    if absorber_list:
        absorber_centers = np.array([center[s] for s in absorber_list])
        for c in sorted(unmerged):
            dists   = haversine_pairs_km(X, center[c], absorber_centers)
            min_d   = float(dists.min())
            nearest = absorber_list[int(np.argmin(dists))]
            if min_d <= absorb_km:
                labels[labels == c] = nearest
                n_absorbed += 1
                if density[center[c]] > density[center[nearest]]:
                    center[nearest] = center[c]
            else:
                kept.add(c)
    else:
        kept |= unmerged

    # -- Phase 3: NLDP proximity merge --
    phase3_list = list(sorted(kept))
    n_phase3_merges = 0

    # Centres are fixed in Phase 3, so the centre distances are computed once. Only pairs ii < jj of
    # live clusters are eligible; argmin returns the first closest pair in (ii, jj) order.
    p3_ids = list(phase3_list)
    p3_centers = np.array([center[c] for c in p3_ids], dtype=int)
    p3_dist = haversine_pairs_km(X, p3_centers[:, None], p3_centers[None, :])
    p3_dist[np.tril_indices(len(p3_ids))] = np.inf

    while len(phase3_list) > 1:
        flat = int(np.argmin(p3_dist))
        best_d = p3_dist.flat[flat]
        if best_d > absorb_km:
            break
        ii, jj = divmod(flat, p3_dist.shape[1])
        ci, cj = p3_ids[ii], p3_ids[jj]
        if density[center[ci]] >= density[center[cj]]:
            winner, loser, k_loser = ci, cj, jj
        else:
            winner, loser, k_loser = cj, ci, ii
        labels[labels == loser] = winner
        phase3_list.remove(loser)
        p3_dist[k_loser, :] = np.inf
        p3_dist[:, k_loser] = np.inf
        n_phase3_merges += 1

    # -- Build final output --
    all_final = sorted(phase3_list)
    remap = {old: new for new, old in enumerate(all_final)}

    final_labels = np.full(n, -1, dtype=int)
    for i in range(n):
        if not noise_mask[i] and labels[i] in remap:
            final_labels[i] = remap[labels[i]]

    final_nldps = np.array([center[c] for c in all_final])

    stats = dict(
        phase1_merges=n_merges, phase1_rejected=n_rejected, oversized=len(oversized),
        unmerged=n_unmerged, absorbed=n_absorbed, phase3_merges=n_phase3_merges,
        noise=int((final_labels == -1).sum()), final_clusters=len(all_final),
    )
    return final_labels, final_nldps, stats


def generate_candidates(area, weak, data, monitor, log, details=None):
    """HC-NLDP on the weak bins W of `area`; returns the final cluster centres (NLDPs) as candidate
    points, in final-cluster order. Pass a dict as `details` to get the intermediate results."""
    X = weak[["latitude", "longitude"]].to_numpy()
    cap_km = round(float(data["d_avg_km"][area]), 3)
    with monitor.stage(area, "nan_search"):
        nan_sets, lam, orphans, hit_max_r = zhu_nan_search(X, max_r=NAN_MAX_R)
    with monitor.stage(area, "density"):
        density = compute_density(X, nan_sets)
    with monitor.stage(area, "nldps"):
        nldps, sub_labels = find_nldps(nan_sets, density)
        noise_mask = np.zeros(len(X), dtype=bool)
        noise_mask[orphans] = True
    # BLAS (the dot products in cross_max_km) on one thread, so the run stays single-threaded
    with monitor.stage(area, "merge"), threadpool_limits(1, user_api="blas"):
        final_labels, final_nldps, stats = diameter_capped_merge(
            X, sub_labels, nldps, nan_sets, noise_mask, density, cap_km
        )
    log.append(f"Area {area}: |W| = {len(X)}, lambda = {lam}{' (hit NAN_MAX_R)' if hit_max_r else ''}, "
               f"orphans = {len(orphans)}, K0 = {len(nldps)}, cap = {cap_km} km, merge {stats}")
    if details is not None:
        details.update(X=X, cap_km=cap_km, lam=lam, nan_sets=nan_sets, density=density, nldps=nldps,
                       sub_labels=sub_labels, noise_mask=noise_mask, final_labels=final_labels,
                       final_nldps=final_nldps, stats=stats)
    return weak.iloc[final_nldps][["s2id20", "latitude", "longitude"]].reset_index(drop=True)
