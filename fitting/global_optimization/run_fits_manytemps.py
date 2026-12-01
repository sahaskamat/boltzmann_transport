"""Run one joint fit per line with python run_fits_manytemps.py."""

import matplotlib.pyplot as plt

from fit_data_manytemps import fit_sample


if __name__ == "__main__":
    fit_sample("LSCO-2609-27E", [25, 30, 35, 50], 41.5)

    plt.show()
