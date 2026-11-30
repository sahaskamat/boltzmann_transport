"""first create the LSCO dispersion"""
from transport.dispersion import LSCOdispersion
from transport.wrappers import calculate_sigma

dispersionInstance = LSCOdispersion(T=190e-3,T1multvalue=-0.128,T11multvalue=0.064,Tzmultvalue=0.036,mumultvalue=0.85)

"""then create the response mesh and collision geometry"""
from transport.fermiSurface import fermiSurface
from transport.scatteringMatrix import scatteringMatrix

fermiSurfaceInstance = fermiSurface(res_z=8,res_xy=64,dispersion=dispersionInstance,doublefermisurface=True)
fermiSurfaceInstance.createFS(tilingformat="variable",alpha=0.1,parallelised=False)
fermiSurfaceInstance.calculateDoping()

scatteringMatrixInstance = scatteringMatrix(dispersionInstance=dispersionInstance,fermiSurfaceInstance=fermiSurfaceInstance)
scatteringMatrixInstance.createAmatrix_Bindependent_isotropic(invtau_iso=2)

#mesh temperature and physical temperature are separate arguments
scatteringMatrixInstance.create_ee_patch_mesh(mesh_temperature_K=20,n_phi=64,n_kz=8)
scatteringMatrixInstance.set_ee_interaction("screened_coulomb", q_screen=0.2, dimensions=2)
scatteringMatrixInstance.createAmatrix_Bindependent_ee_patches(temperature_K=20, strength=7e4, n_energy=11)
scatteringMatrixInstance.createAmatrix_Bindependent_ee_patches(temperature_K=20, strength=7e4, n_energy=11)
scatteringMatrixInstance.A_Bindependent += scatteringMatrixInstance.symmetrized_ee_matrix()



#fix only the arbitrary constant offset of alpha; no residual scattering
import numpy as np
#weights = scatteringMatrixInstance.ee_state_weights
#scatteringMatrixInstance.A_Bindependent += np.outer(np.ones(scatteringMatrixInstance.n),weights/np.sum(weights))

#zero field in plane resistivity
scatteringMatrixInstance.createAmatrix_Bdependent([0,0,0])
print("rho_xx=",np.linalg.inv(calculate_sigma(scatteringMatrixInstance))[0,0]/10,"uOhm cm")

"""calculate ADMR for B=41.5 T, phi=0 and 54 degrees"""
from matplotlib import pyplot as plt
from transport.conductivity import Conductivity

for phi in [0,15,30,45]:
    rhozz_array,theta_array = np.zeros(20),np.linspace(0,90,20)
    for idx,theta in enumerate(theta_array):
        B = 41.5*np.array([np.sin(np.radians(theta))*np.cos(np.radians(phi)),np.sin(np.radians(theta))*np.sin(np.radians(phi)),np.cos(np.radians(theta))])
        scatteringMatrixInstance.createAmatrix_Bdependent(B)
        conductivityInstance = Conductivity(scatteringMatrixInstance)
        conductivityInstance.createAlpha()
        conductivityInstance.createSigma()
        rhozz_array[idx] = np.linalg.inv(conductivityInstance.sigma)[2,2]/10000
    plt.plot(theta_array,rhozz_array,label=f"phi = {phi} degrees")

plt.xlabel(r"$\theta$ (degrees)")
plt.ylabel(r"$\rho_{zz}$ (m$\Omega$ cm)")
plt.title("20 K, B = 41.5 T, deterministic patches")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 6))
SM_plot = -scatteringMatrixInstance.A_Bindependent.copy()
np.fill_diagonal(SM_plot, 0)
plt.imshow(SM_plot, aspect='auto', origin='upper', cmap='viridis')
plt.colorbar()
plt.show()