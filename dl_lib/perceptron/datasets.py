import numpy as np


def create_dataset(n):
    x = np.arange(n)
    dataset = []
    for i in x:
        dataset.append((i, i * 2))
    return dataset


def and_dataset():
    return [([False, False], False), ([False, True], False), ([True, False], False), ([True, True], True)]


def or_dataset():
    return [([False, False], False), ([False, True], True), ([True, False], True), ([True, True], True)]
