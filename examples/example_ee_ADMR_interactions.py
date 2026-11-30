"""first create the LSCO dispersion"""
from transport.dispersion import LSCOdispersion

dispersionInstance = LSCOdispersion(T=190e-3,T1multvalue=-0.128,T11multvalue=0.064,Tzmultvalue=0.033,mumultvalue=0.87)

"""then create the response mesh and collision geometry"""
from transport.fermiSurface import fermiSurface
from transport.scatteringMatrix import scatteringMatrix

fermiSurfaceInstance = fermiSurface(res_z=8,res_xy=64,dispersion=dispersionInstance,doublefermisurface=True)
fermiSurfaceInstance.createFS(tilingformat="regular",parallelised=False)
scatteringMatrixInstance = scatteringMatrix(dispersionInstance=dispersionInstance,fermiSurfaceInstance=fermiSurfaceInstance)
scatteringMatrixInstance.createAmatrix_Bindependent_isotropic(invtau_iso=0)

#mesh temperature and physical temperature are separate arguments
scatteringMatrixInstance.create_ee_patch_mesh(mesh_temperature_K=5,n_phi=64,n_kz=8)

#static, screened 2D Coulomb amplitude; q_screen is in inverse angstroms
#0.2 is an illustrative screening wavevector, not a fitted LSCO value
scatteringMatrixInstance.set_ee_interaction("constant",q_screen=100,dimensions=3)
scatteringMatrixInstance.createAmatrix_Bindependent_ee_patches(temperature_K=5,strength=7e4,n_energy=5)
#preserve impurity scattering; replace only the previous ee contribution
scatteringMatrixInstance.add_ee_to_A_Bindependent(symmetrize=True,fix_constant=True)
import numpy as np

"""calculate ADMR for B=41.5 T, phi=0 and 54 degrees"""
from matplotlib import pyplot as plt
from transport.conductivity import Conductivity

for phi in [0,45]:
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
plt.title("20 K, B = 41.5 T, screened Coulomb")
plt.legend()
plt.tight_layout()
plt.show()
