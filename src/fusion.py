import numpy as np

def average_fusion(branch_a_probs, branch_b_probs):
    return (branch_a_probs + branch_b_probs) / 2.0

def weighted_fusion(branch_a_probs, branch_b_probs, w_a=0.5, w_b=0.5):
    return (w_a * branch_a_probs) + (w_b * branch_b_probs)

def get_predictions(fused_probs):
    return np.argmax(fused_probs, axis=1)