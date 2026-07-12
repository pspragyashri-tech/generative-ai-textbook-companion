"""
Chapter 1, Programming Exercise (Section 1.14): Weighted Character Generator
Reference solution.

Task: Extend Program 1.2 so that character frequencies are non-uniform
(e.g., 'A' should be twice as likely as the other characters), and
verify empirically that the generated sequence reflects this bias.
"""

import numpy as np
from collections import Counter

chars = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

# 'A' is twice as likely as each of the other six characters.
# Weights must sum to 1: give A weight 2, others weight 1 -> total 8.
weights = [2, 1, 1, 1, 1, 1, 1]
probabilities = [w / sum(weights) for w in weights]

generated_text = "".join(np.random.choice(chars, size=2000, p=probabilities))

print("Sample of generated sequence:", generated_text[:40], "...")

counts = Counter(generated_text)
print("\nEmpirical character frequencies (2000 samples):")
for c in chars:
    print(f"  {c}: {counts[c]:4d}  (expected ~{probabilities[chars.index(c)]*2000:.0f})")

# Expected: 'A' should appear roughly twice as often as each other character,
# confirming the model is sampling from the intended (non-uniform) P(x).
