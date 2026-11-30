"""first create the LSCO dispersion"""
from transport.dispersion import LSCOdispersion

dispersionInstance = LSCOdispersion(T=190e-3,T1multvalue=-0.128,T11multvalue=0.064,Tzmultvalue=0.033,mumultvalue=0.87)

"""then create a discretized fermi surface using this dispersion"""
from transport.fermiSurface import fermiSurface

fermiSurfaceInstance = fermiSurface(res_z=8,res_xy=32,dispersion=dispersionInstance,doublefermisurface=True)
fermiSurfaceInstance.createFS(tilingformat="regular",parallelised=False)

"""then create a scattering matrix"""
from transport.scatteringMatrix import scatteringMatrix

scatteringMatrixInstance = scatteringMatrix(dispersionInstance=dispersionInstance,fermiSurfaceInstance=fermiSurfaceInstance)
scatteringMatrixInstance.createAmatrix_Bindependent_isotropic(invtau_iso=0)
scatteringMatrixInstance.createAmatrix_Bdependent([0,0,0])

"""for each temperature, calculate the ee matrix and the conductivity"""
import numpy as np
from matplotlib import pyplot as plt
from transport.conductivity import Conductivity

temperature_array = np.array([4,8,12,20]) #temperature in K; T=0 has no ee relaxation
rhoxx_array = np.zeros(len(temperature_array))
seeds = range(3) #average three independent samples, as in the benchmark

for idx,temperature in enumerate(temperature_array):
    for seed in seeds:
        #constant strength at every temperature; includes normal and Umklapp collisions
        scatteringMatrixInstance.createAmatrix_Bindependent_ee(temperature_K=temperature,strength=1e6,n_samples=2**22,seed=seed)
        scatteringMatrixInstance.A_Bindependent = scatteringMatrixInstance.symmetrized_ee_matrix()

        #fix only the arbitrary constant offset of alpha; this does not add residual scattering
        weights = scatteringMatrixInstance.ee_state_weights
        scatteringMatrixInstance.A_Bindependent += np.outer(np.ones(scatteringMatrixInstance.n),weights/np.sum(weights))

        conductivityInstance = Conductivity(scatteringMatrixInstance)
        conductivityInstance.createAlpha()
        conductivityInstance.createSigma()
        rhoxx_array[idx] += np.linalg.inv(conductivityInstance.sigma)[0,0]/10/len(seeds) #uOhm-cm

    print(f"T = {temperature} K: rho_xx = {rhoxx_array[idx]:.4f} uOhm-cm")

print("Fitted temperature exponent =",np.polyfit(np.log(temperature_array),np.log(rhoxx_array),1)[0])

#plot ADMR
plt.plot(temperature_array**2,rhoxx_array,"o-")
plt.xlabel(r"$T^2$ (K$^2$)")
plt.ylabel(r"$\rho_{xx}$ ($\mu\Omega$ cm)")
plt.tight_layout()
plt.show()


