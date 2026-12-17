import numpy as np
import matplotlib.pyplot as plt
from transport.wrappers import load_data_nov2026

temps = [5,10,15,20,25,30,35,40,50,60,75,100]
fig,axes = plt.subplots(nrows=1,ncols=len(temps))

for idx,T in enumerate(temps):
    for phi in [0,45]:
        theta,rho = load_data_nov2026(sample="LSCO-2609-20A",field=41.5,phi=phi,temp=T)
        axes[idx].plot(theta,rho,label=f'phi={phi}')

    axes[idx].set_title(f'T={T}K')
    axes[idx].set_xlabel('Theta (degrees)')
    axes[idx].set_ylabel('Rho')
    axes[idx].legend()

plt.show()
    