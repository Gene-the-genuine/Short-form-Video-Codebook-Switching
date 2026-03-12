"""Codebook texture affinity analysis.

Build code-code affinity matrix from spatial co-occurrence in token maps,
then analyze natural cluster structure to determine K for MoE.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import laplacian
from scipy.linalg import eigh
from sklearn.cluster import SpectralClustering


def build_cooccurrence(token_maps, n_codes=1024, window=1):
    """Build co-occurrence matrix: C[i,j] = how often code i and j are spatial neighbors."""
    C = np.zeros((n_codes, n_codes), dtype=np.float64)
    n_frames, H, W = token_maps.shape

    for f in range(n_frames):
        tmap = token_maps[f]
        for dy in range(-window, window + 1):
            for dx in range(-window, window + 1):
                if dy == 0 and dx == 0:
                    continue
                # Shift and count co-occurrences
                y1 = max(0, dy)
                y2 = min(H, H + dy)
                x1 = max(0, dx)
                x2 = min(W, W + dx)

                center = tmap[y1:y2, x1:x2].ravel()
                neighbor = tmap[y1 - dy:y2 - dy, x1 - dx:x2 - dx].ravel()

                for c, n in zip(center, neighbor):
                    C[c, n] += 1

    # Symmetrize and normalize
    C = (C + C.T) / 2
    row_sum = C.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    C_norm = C / row_sum  # row-normalized: P(neighbor=j | center=i)
    return C, C_norm


def spectral_gap_analysis(affinity, max_k=16):
    """Compute Laplacian eigenvalues to find natural number of clusters."""
    # Degree matrix and normalized Laplacian
    L = laplacian(affinity, normed=True)
    eigenvalues = eigh(L, eigvals_only=True, subset_by_index=[0, max_k + 1])
    eigenvalues = np.sort(eigenvalues)
    # Spectral gap: largest jump between consecutive eigenvalues
    gaps = np.diff(eigenvalues[:max_k + 1])
    return eigenvalues[:max_k + 1], gaps


def main():
    base = "/home/jaeyong/Shorts_SR/lar_sr_video/checkpoints_exp_large"
    out_dir = "/home/jaeyong/Shorts_SR/lar_sr_video/analysis"

    codebook = np.load(f"{base}/codebook_K1024_D16.npy")  # (1024, 16)
    token_maps = np.load(f"{base}/token_sequences_50frames.npy")  # (50, 128, 128)
    n_codes = codebook.shape[0]

    print(f"Codebook: {codebook.shape}, Token maps: {token_maps.shape}")

    # 1. Co-occurrence affinity
    print("Building co-occurrence matrix (8-connected, window=1)...")
    C_raw, C_norm = build_cooccurrence(token_maps, n_codes, window=1)
    print(f"  Non-zero entries: {(C_raw > 0).sum()} / {n_codes * n_codes}")
    print(f"  Sparsity: {1 - (C_raw > 0).sum() / (n_codes * n_codes):.3f}")

    # 2. Cosine similarity (embedding space)
    cb_norm = codebook / (np.linalg.norm(codebook, axis=1, keepdims=True) + 1e-8)
    cosine_sim = cb_norm @ cb_norm.T  # (1024, 1024)

    # 3. Combined affinity: co-occurrence × cosine (texture relationship)
    # Co-occurrence captures "used together", cosine captures "similar embedding"
    affinity = C_norm * np.maximum(cosine_sim, 0)
    np.fill_diagonal(affinity, 0)

    # 4. Spectral gap analysis
    print("Spectral gap analysis...")
    eigenvalues, gaps = spectral_gap_analysis(C_norm + C_norm.T, max_k=16)
    print(f"  First 12 eigenvalues: {eigenvalues[:12].round(5)}")
    print(f"  Gaps: {gaps[:11].round(5)}")
    suggested_k = np.argmax(gaps[1:]) + 2  # skip trivial gap at k=1
    print(f"  Suggested K (max gap): {suggested_k}")

    # 5. Try spectral clustering for K = 2, 3, 4, 6, 8
    K_candidates = [2, 3, 4, 6, 8]
    cluster_results = {}
    for K in K_candidates:
        sc = SpectralClustering(n_clusters=K, affinity='precomputed', random_state=42)
        labels = sc.fit_predict(C_norm + C_norm.T + 1e-8 * np.eye(n_codes))
        sizes = [np.sum(labels == k) for k in range(K)]
        cluster_results[K] = {
            'labels': labels,
            'sizes': sizes,
            'balance': min(sizes) / max(sizes),
        }
        print(f"  K={K}: sizes={sizes}, balance={cluster_results[K]['balance']:.3f}")

    # ======== Visualization ========
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))

    # (a) Raw co-occurrence matrix
    ax = axes[0, 0]
    # Sort by most-used codes for better visibility
    usage = C_raw.sum(axis=1)
    sort_idx = np.argsort(-usage)
    im = ax.imshow(np.log1p(C_raw[sort_idx][:, sort_idx]), cmap='hot', aspect='auto')
    ax.set_title("Co-occurrence (log scale, sorted by usage)")
    ax.set_xlabel("Code index (sorted)")
    ax.set_ylabel("Code index (sorted)")
    plt.colorbar(im, ax=ax)

    # (b) Cosine similarity
    ax = axes[0, 1]
    im = ax.imshow(cosine_sim[sort_idx][:, sort_idx], cmap='RdBu_r', vmin=-0.5, vmax=1, aspect='auto')
    ax.set_title("Cosine similarity (sorted by usage)")
    plt.colorbar(im, ax=ax)

    # (c) Spectral gap
    ax = axes[0, 2]
    ax.bar(range(2, len(gaps) + 1), gaps[:-1], color='steelblue')
    ax.axvline(x=suggested_k, color='red', linestyle='--', label=f'Suggested K={suggested_k}')
    ax.set_xlabel("K (number of clusters)")
    ax.set_ylabel("Spectral gap (λ_k+1 - λ_k)")
    ax.set_title("Spectral Gap Analysis")
    ax.legend()

    # (d, e, f) Cluster visualizations for top-3 K candidates
    # Use PCA for 2D projection
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    cb_2d = pca.fit_transform(cb_norm)

    for idx, K in enumerate([suggested_k, 4, 8]):
        if K not in cluster_results:
            sc = SpectralClustering(n_clusters=K, affinity='precomputed', random_state=42)
            labels = sc.fit_predict(C_norm + C_norm.T + 1e-8 * np.eye(n_codes))
            sizes = [np.sum(labels == k) for k in range(K)]
            cluster_results[K] = {'labels': labels, 'sizes': sizes, 'balance': min(sizes)/max(sizes)}

        ax = axes[1, idx]
        labels = cluster_results[K]['labels']
        sizes = cluster_results[K]['sizes']
        for k in range(K):
            mask = labels == k
            ax.scatter(cb_2d[mask, 0], cb_2d[mask, 1], s=8, alpha=0.6,
                       label=f'C{k} ({sizes[k]})')
        ax.set_title(f"K={K} Spectral Clusters (PCA 2D)")
        ax.legend(fontsize=7, ncol=2)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    plt.suptitle("Codebook Texture Affinity Analysis\n"
                 "(Co-occurrence from 50 frames × 128×128 token maps)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{out_dir}/codebook_affinity_analysis.png", dpi=150)
    print(f"\nSaved: {out_dir}/codebook_affinity_analysis.png")

    # Save cluster labels for suggested K
    np.save(f"{out_dir}/cluster_labels_K{suggested_k}.npy", cluster_results[suggested_k]['labels'])
    print(f"Saved: {out_dir}/cluster_labels_K{suggested_k}.npy")

    # Also save for K=4 as default
    if 4 in cluster_results:
        np.save(f"{out_dir}/cluster_labels_K4.npy", cluster_results[4]['labels'])
        print(f"Saved: {out_dir}/cluster_labels_K4.npy")


if __name__ == "__main__":
    main()
