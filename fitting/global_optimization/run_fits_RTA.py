"""Run one joint fit per line with python run_fits_RTA.py."""

import matplotlib.pyplot as plt

from fit_data_RTA import fit_sample


if __name__ == "__main__":
    # Use theta_ranges={30: (-14, 60), 35: (-14, 45)} to limit those temperatures.
    fit_sample("LSCO-2609-24A", 
               [10,15,20,25,30,35, 40, 50,60,75,100], 
               41.5, 
               theta_ranges={10: (-14, 45), 15: (-14, 50), 20: (-14,60)}, 
               error_bars=True)

    plt.show()
