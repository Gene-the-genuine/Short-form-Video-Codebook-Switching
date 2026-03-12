"""Analyze what the 2 macro-clusters represent.

For each cluster, examine:
1. Code embedding statistics (norm, variance)
2. Spatial distribution in token maps (where do they appear?)
3. Overlay on actual frames to see what textures they correspond to
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main():
    base = "/home/jaeyong/Shorts_SR/lar_sr_video/checkpoints_exp_large"
    out_dir = "/home/jaeyong/Shorts_SR/lar_sr_video/analysis"

    codebook = np.load(f"{base}/codebook_K1024_D16.npy")      # (1024, 16)
    token_maps = np.load(f"{base}/token_sequences_50frames.npy")  # (50, 128, 128)
    labels_k2 = np.load(f"{out_dir}/cluster_labels_K2.npy")    # (1024,)

    cluster_0_codes = np.where(labels_k2 == 0)[0]
    cluster_1_codes = np.where(labels_k2 == 1)[0]
    print(f"Cluster 0: {len(cluster_0_codes)} codes")
    print(f"Cluster 1: {len(cluster_1_codes)} codes")

    # 1. Embedding statistics per cluster
    cb_norm = np.linalg.norm(codebook, axis=1)
    for c, name in [(cluster_0_codes, "Cluster 0"), (cluster_1_codes, "Cluster 1")]:
        emb = codebook[c]
        norms = cb_norm[c]
        print(f"\n{name} ({len(c)} codes):")
        print(f"  L2 norm: mean={norms.mean():.4f}, std={norms.std():.4f}")
        print(f"  Per-dim mean: {emb.mean(axis=0).round(3)}")
        print(f"  Per-dim std:  {emb.std(axis=0).round(3)}")
        # Intra-cluster cosine similarity
        emb_n = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        cos = emb_n @ emb_n.T
        np.fill_diagonal(cos, 0)
        print(f"  Intra-cluster cosine sim: mean={cos.mean():.4f}")

    # 2. Usage frequency per cluster
    total_usage = np.zeros(1024)
    for f in range(token_maps.shape[0]):
        codes, counts = np.unique(token_maps[f], return_counts=True)
        total_usage[codes] += counts
    total_usage /= token_maps.shape[0]  # per-frame average

    c0_usage = total_usage[cluster_0_codes].sum()
    c1_usage = total_usage[cluster_1_codes].sum()
    total = c0_usage + c1_usage
    print(f"\nUsage share: Cluster 0 = {c0_usage/total:.1%}, Cluster 1 = {c1_usage/total:.1%}")

    # 3. Spatial cluster maps for 8 frames
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))

    # Create cluster lookup: for each code, which cluster?
    code_to_cluster = np.zeros(1024, dtype=int)
    code_to_cluster[cluster_1_codes] = 1

    cmap = ListedColormap(['#3498db', '#e74c3c'])  # blue=C0, red=C1

    frames_to_show = [0, 5, 10, 15, 20, 25, 30, 35]
    for i, f_idx in enumerate(frames_to_show):
        row, col = i // 4, (i % 4)

        tmap = token_maps[f_idx]
        cluster_map = code_to_cluster[tmap]  # (128, 128) of 0 or 1

        ax = axes[row, col]
        ax.imshow(cluster_map, cmap=cmap, interpolation='nearest', vmin=0, vmax=1)
        c0_pct = (cluster_map == 0).mean()
        ax.set_title(f"Frame {f_idx}\nC0(blue)={c0_pct:.0%} C1(red)={1-c0_pct:.0%}", fontsize=10)
        ax.axis('off')

    # Row 3: Analysis plots
    # (a) Usage distribution per cluster
    ax = axes[2, 0]
    ax.hist(total_usage[cluster_0_codes], bins=30, alpha=0.7, label=f'C0 ({len(cluster_0_codes)})', color='#3498db')
    ax.hist(total_usage[cluster_1_codes], bins=30, alpha=0.7, label=f'C1 ({len(cluster_1_codes)})', color='#e74c3c')
    ax.set_xlabel("Avg usage per frame")
    ax.set_ylabel("Number of codes")
    ax.set_title("Usage frequency distribution")
    ax.legend()

    # (b) L2 norm distribution
    ax = axes[2, 1]
    ax.hist(cb_norm[cluster_0_codes], bins=30, alpha=0.7, label='C0', color='#3498db')
    ax.hist(cb_norm[cluster_1_codes], bins=30, alpha=0.7, label='C1', color='#e74c3c')
    ax.set_xlabel("L2 norm")
    ax.set_title("Code embedding L2 norm")
    ax.legend()

    # (c) PCA 2D with cluster coloring
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    cb_normalized = codebook / (np.linalg.norm(codebook, axis=1, keepdims=True) + 1e-8)
    cb_2d = pca.fit_transform(cb_normalized)
    ax = axes[2, 2]
    ax.scatter(cb_2d[cluster_0_codes, 0], cb_2d[cluster_0_codes, 1],
               s=10, alpha=0.5, c='#3498db', label=f'C0 ({len(cluster_0_codes)})')
    ax.scatter(cb_2d[cluster_1_codes, 0], cb_2d[cluster_1_codes, 1],
               s=10, alpha=0.5, c='#e74c3c', label=f'C1 ({len(cluster_1_codes)})')
    ax.set_title("PCA 2D projection")
    ax.legend()

    # (d) Spatial frequency analysis: are clusters spatially coherent?
    ax = axes[2, 3]
    # For each frame, compute the "boundary ratio" between clusters
    boundary_ratios = []
    for f in range(token_maps.shape[0]):
        cmap_f = code_to_cluster[token_maps[f]]
        # Count horizontal + vertical boundaries
        h_boundary = np.sum(cmap_f[:, :-1] != cmap_f[:, 1:])
        v_boundary = np.sum(cmap_f[:-1, :] != cmap_f[1:, :])
        total_edges = 2 * 127 * 128
        boundary_ratios.append((h_boundary + v_boundary) / total_edges)
    ax.hist(boundary_ratios, bins=20, color='gray', alpha=0.7)
    ax.axvline(np.mean(boundary_ratios), color='red', linestyle='--',
               label=f'Mean={np.mean(boundary_ratios):.3f}')
    # Random baseline: if independent, ratio ≈ 2*p*(1-p)
    p = len(cluster_0_codes) / 1024
    random_baseline = 2 * p * (1 - p)
    ax.axvline(random_baseline, color='blue', linestyle='--',
               label=f'Random={random_baseline:.3f}')
    ax.set_xlabel("Cluster boundary ratio")
    ax.set_title("Spatial coherence\n(lower = more coherent)")
    ax.legend(fontsize=8)

    # Row 4: Zoomed spatial maps showing texture patterns
    # Pick a frame and show token map, cluster map, and border regions
    f_idx = 10
    tmap = token_maps[f_idx]
    cmap_f = code_to_cluster[tmap]

    ax = axes[3, 0]
    ax.imshow(tmap, cmap='tab20', interpolation='nearest')
    ax.set_title(f"Token index map (frame {f_idx})")
    ax.axis('off')

    ax = axes[3, 1]
    ax.imshow(cmap_f, cmap=ListedColormap(['#3498db', '#e74c3c']),
              interpolation='nearest', vmin=0, vmax=1)
    ax.set_title(f"Cluster map (frame {f_idx})")
    ax.axis('off')

    # Zoom into 32x32 patch
    ax = axes[3, 2]
    ax.imshow(cmap_f[32:64, 32:64], cmap=ListedColormap(['#3498db', '#e74c3c']),
              interpolation='nearest', vmin=0, vmax=1)
    ax.set_title("Zoomed 32×32 patch")
    ax.axis('off')

    ax = axes[3, 3]
    ax.imshow(tmap[32:64, 32:64], cmap='tab20', interpolation='nearest')
    ax.set_title("Zoomed token indices")
    ax.axis('off')

    plt.suptitle("Macro-Cluster (K=2) Analysis: What do the clusters represent?",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{out_dir}/cluster_meaning_K2.png", dpi=150)
    print(f"\nSaved: {out_dir}/cluster_meaning_K2.png")


if __name__ == "__main__":
    main()
