"""Run the fits below from the project root with python run_fits.py."""

import matplotlib.pyplot as plt

from fit_data import fit_sample


if __name__ == "__main__":
    # Each fit takes a sample folder name, temperature in K, and field in T.
    fit_sample("LSCO-2609-27A", 30, 41.5)

    plt.show()
