"""
Chapter 1, Programming Exercise (Section 1.14): Bimodal Distribution
Reference solution.

Task: Modify Program 1.1 so that it generates data from a bimodal
distribution (a mixture of two Gaussians with different means) instead
of a single normal distribution, and plot the resulting histogram.
"""

import tensorflow as tf
import matplotlib.pyplot as plt

# Two Gaussian components with different means/std-devs
cluster_a = tf.random.normal(shape=(500,), mean=30, stddev=5)
cluster_b = tf.random.normal(shape=(500,), mean=70, stddev=8)

# Mix the two components into a single bimodal dataset
data = tf.concat([cluster_a, cluster_b], axis=0).numpy()

plt.hist(data, bins=40, color="#4472C4", edgecolor="white")
plt.title("Bimodal Synthetic Data Distribution")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.savefig("exercise1_14_1_output.png", dpi=150)
plt.show()

# Note: a real generative model would learn this bimodal shape directly
# from data rather than having it hand-specified, but this exercise
# illustrates that P(x) need not be a single, simple normal distribution.
