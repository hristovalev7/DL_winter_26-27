import numpy as np


def create_dataset(n):
    x = np.arange(n)
    dataset = []
    for i in x:
        dataset.append((i, i * 2))
    return dataset


def and_dataset():
    return [
        (np.array([0.0, 0.0]), 0.0),
        (np.array([0.0, 1.0]), 0.0),
        (np.array([1.0, 0.0]), 0.0),
        (np.array([1.0, 1.0]), 1.0),
    ]


def or_dataset():
    return [
        (np.array([0.0, 0.0]), 0.0),
        (np.array([0.0, 1.0]), 1.0),
        (np.array([1.0, 0.0]), 1.0),
        (np.array([1.0, 1.0]), 1.0),
    ]


def nand_dataset():
    return [
        (np.array([0.0, 0.0]), 1.0),
        (np.array([0.0, 1.0]), 1.0),
        (np.array([1.0, 0.0]), 1.0),
        (np.array([1.0, 1.0]), 0.0),
    ]


def xor_dataset():
    return [
        (np.array([0.0, 0.0]), 0.0),
        (np.array([0.0, 1.0]), 1.0),
        (np.array([1.0, 0.0]), 1.0),
        (np.array([1.0, 1.0]), 0.0),
    ]


def square_dataset():
    return [
        (0.0, 0.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (2.0, 4.0),
        (-2.0, 4.0),
        (3.0, 9.0),
        (-3.0, 9.0),
        (4.0, 16.0),
        (-4.0, 16.0),
        (5.0, 25.0),
        (-5.0, 25.0),
        (6.0, 36.0),
        (-6.0, 36.0),
        (7.0, 49.0),
        (-7.0, 49.0),
        (8.0, 64.0),
        (-8.0, 64.0),
    ]
