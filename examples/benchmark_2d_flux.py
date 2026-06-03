#!/usr/bin/env python
"""Simple benchmark for 2D flux evaluation."""

import time

import numpy as np

from fluxzilla import get_flux


def benchmark_2d_flux(n_energy=100, n_coszen=100):
    energies = np.logspace(0, 3, n_energy)
    coszens = np.linspace(-1, 1, n_coszen)

    start = time.perf_counter()
    flux = get_flux(
                energy=energies,
                coszen=coszens,
                flavor="numu",
                location="ino",
                shield=False,
                solar="solmin",
                azimuth=None,
            )
    elapsed = time.perf_counter() - start

    print(f"2D grid: {n_energy} x {n_coszen}")
    print(f"Time: {elapsed:.6f} s")
    print(f"Evaluations/sec: {(n_energy * n_coszen) / elapsed:.0f}")
    return flux


if __name__ == "__main__":
    benchmark_2d_flux()
    benchmark_2d_flux()
    benchmark_2d_flux()
