"""
Chapter 1, Programming Exercise (Section 1.14) and Mini Project 1.1.
Reference solution.

Implements Algorithm 1.2 (Latent-Space Interpolation Procedure) for a toy
2-D latent space and reproduces a figure similar to Figure 1.11.

This same script, extended with the reflection paragraph described in the
chapter, also serves as a reference solution for Mini Project 1.1.
"""

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)

# Step 1: synthetic 2-D dataset with two Gaussian clusters ("classes")
cluster_a = rng.normal(loc=(-2.2, -1.0), scale=0.35, size=(40, 2))
cluster_b = rng.normal(loc=(2.4, 1.6), scale=0.35, size=(40, 2))

# Step 2: estimate mean/std of each cluster (compare with Worked Example 1.1)
mean_a, std_a = cluster_a.mean(axis=0), cluster_a.std(axis=0)
mean_b, std_b = cluster_b.mean(axis=0), cluster_b.std(axis=0)
print("Cluster A -> mean:", mean_a, " std:", std_a)
print("Cluster B -> mean:", mean_b, " std:", std_b)


def interpolate(z_a, z_b, k=6):
    """Algorithm 1.2: Latent-Space Interpolation Procedure."""
    points = []
    for i in range(k):
        t_i = i / (k - 1)
        z_i = (1 - t_i) * np.array(z_a) + t_i * np.array(z_b)
        points.append(z_i)
    return np.array(points)


# Step 3: interpolate between the two cluster centroids
path = interpolate(mean_a, mean_b, k=6)
print("\nInterpolated latent points:\n", path)

# Step 4: plot clusters + interpolation path (compare with Figure 1.11)
plt.figure(figsize=(7, 6))
plt.scatter(cluster_a[:, 0], cluster_a[:, 1], s=18, color="#4472C4", label="Class A region")
plt.scatter(cluster_b[:, 0], cluster_b[:, 1], s=18, color="#ED7D31", label="Class B region")
plt.plot(path[:, 0], path[:, 1], "--", color="#1F4E79", linewidth=1.5)
plt.scatter(path[:, 0], path[:, 1], s=60, color="#1F4E79", zorder=5, label="Interpolated latent points")
plt.xlabel("Latent dimension 1")
plt.ylabel("Latent dimension 2")
plt.title("Latent-Space Interpolation (Mini Project 1.1 / Exercise 1.14.3)")
plt.legend()
plt.tight_layout()
plt.savefig("exercise1_14_3_output.png", dpi=150)
plt.show()

# Step 5 (Mini Project only): written reflection.
# See chapter-01/solutions/chapter01_solutions.md for grading guidance on
# what a strong reflection paragraph should cover.
