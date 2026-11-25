import numpy as np


def create_dataset(n):
    x = np.arange(n)
    dataset = []
    for i in x:
        dataset.append((i, i * 2))
    return dataset


def and_dataset():
    return [([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], 1)]


def or_dataset():
    return [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 1)]


def nand_dataset():
    return [([0, 0], 1), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]


def xor_dataset():
    return [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]
