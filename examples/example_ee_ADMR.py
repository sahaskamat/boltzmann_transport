"""first create the LSCO dispersion"""
from transport.dispersion import LSCOdispersion

dispersionInstance = LSCOdispersion(T=190e-3,T1multvalue=-0.128,T11multvalue=0.064,Tzmultvalue=0.04,mumultvalue=0.84)

"""then create a discretized fermi surface using this dispersion"""
from transport.fermiSurface import fermiSurface

fermiSurfaceInstance = fermiSurface(res_z=10,res_xy=200,dispersion=dispersionInstance,doublefermisurface=True)
fermiSurfaceInstance.createFS(tilingformat="variable",alpha=0.1,parallelised=False)
fermiSurfaceInstance.calculateDoping()

"""then create a scattering matrix"""
from transport.scatteringMatrix import scatteringMatrix

scatteringMatrixInstance = scatteringMatrix(dispersionInstance=dispersionInstance,fermiSurfaceInstance=fermiSurfaceInstance)
scatteringMatrixInstance.createAmatrix_Bindependent_isotropic(invtau_iso=2)

"""calculate ADMR at 20 K for B=41.5 T, phi=0 and 54 degrees"""
import numpy as np
from matplotlib import pyplot as plt
from transport.conductivity import Conductivity

phi_array = [0,45]
theta_array = np.linspace(-10,100,20) #theta=0 is along c; theta=90 is in plane
rhozz_array = np.zeros((len(phi_array),len(theta_array)))
seeds = range(3)

for seed in seeds:
    #calculate the ee matrix once per seed, then reuse it for every field angle
    scatteringMatrixInstance.createAmatrix_Bindependent_ee(temperature_K=5,strength=100e4,n_samples=2**20,seed=seed)
    scatteringMatrixInstance.A_Bindependent = scatteringMatrixInstance.symmetrized_ee_matrix()

    #fix only the arbitrary constant offset of alpha; no residual scattering
    weights = scatteringMatrixInstance.ee_state_weights
    scatteringMatrixInstance.A_Bindependent += np.outer(np.ones(scatteringMatrixInstance.n),weights/np.sum(weights))

    for i_phi,phi in enumerate(phi_array):
        for idx,theta in enumerate(theta_array):
            #magnetic field vector in cartesian coordinates
            B = 41.5*np.array([np.sin(np.radians(theta))*np.cos(np.radians(phi)),np.sin(np.radians(theta))*np.sin(np.radians(phi)),np.cos(np.radians(theta))])
            scatteringMatrixInstance.createAmatrix_Bdependent(B)

            #calculate the conductivity and invert the full tensor
            conductivityInstance = Conductivity(scatteringMatrixInstance)
            conductivityInstance.createAlpha()
            conductivityInstance.createSigma()
            rhozz_array[i_phi,idx] += np.linalg.inv(conductivityInstance.sigma)[2,2]/10000/len(seeds) #mOhm-cm

for i_phi,phi in enumerate(phi_array):
    plt.plot(theta_array,rhozz_array[i_phi],label=f"phi = {phi} degrees")

#plot ADMR
plt.xlabel(r"$\theta$ (degrees)")
plt.ylabel(r"$\rho_{zz}$ (m$\Omega$ cm)")
plt.title("20 K, B = 41.5 T")
plt.legend()
plt.tight_layout()
plt.show()

#plot scattering matrix
SM_plot = -scatteringMatrixInstance.A_Bindependent.copy()
np.fill_diagonal(SM_plot, 0)
plt.imshow(SM_plot, aspect='auto', origin='upper', cmap='viridis')
plt.colorbar()
plt.show()
