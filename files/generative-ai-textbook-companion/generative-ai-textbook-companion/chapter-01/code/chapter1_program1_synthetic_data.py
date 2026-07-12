"""
Chapter 1, Program 1.1: Generating Synthetic Data Using TensorFlow
Companion code for: Generative AI: Foundations, Architectures, Intelligence, and Applications

Objective: Generate data samples from a normal distribution and visualize them.
"""

import tensorflow as tf
import matplotlib.pyplot as plt

# Generate synthetic data
samples = tf.random.normal(shape=(1000,), mean=50, stddev=10)

# Convert tensor to numpy
data = samples.numpy()

# Plot histogram
plt.hist(data, bins=30)
plt.title("Generated Data Distribution")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.savefig("program1_1_output.png", dpi=150)
plt.show()
