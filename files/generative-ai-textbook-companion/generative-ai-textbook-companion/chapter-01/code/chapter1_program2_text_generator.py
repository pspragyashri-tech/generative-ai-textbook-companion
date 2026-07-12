"""
Chapter 1, Program 1.2: Simple Text Generator Using TensorFlow
Companion code for: Generative AI: Foundations, Architectures, Intelligence, and Applications

Objective: Generate random sequences of characters.
"""

import numpy as np
import tensorflow as tf

# Sample characters
chars = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

# Generate random text
generated_text = ""
for i in range(20):
    generated_text += np.random.choice(chars)

print("Generated Sequence:", generated_text)
