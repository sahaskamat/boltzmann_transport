import numpy as np
import scipy as sp

def kronecker_delta(x,y,atol=1e-5):
    """Takes in two numbers and returns 1 if they are the same, 0 otherwise"""
    return np.isclose(x,y,atol=atol).astype(int)

class Conductivity:
    """Solve for the response and integrate the conductivity tensor."""
    def __init__(self,scatteringMatrixInstance):
        self.SMInstance = scatteringMatrixInstance
        grad = scatteringMatrixInstance.dedk_list
        area = scatteringMatrixInstance.patcharealist
        self.current = (3.699 / (4 * np.pi**3)) * grad.T * (area / np.linalg.norm(grad, axis=1))

    def _solve(self, matrix, invtau_iso=0):
        if invtau_iso:
            matrix = matrix.copy()
            if sp.sparse.issparse(matrix):
                matrix.setdiag(matrix.diagonal() + invtau_iso)
            else:
                matrix.flat[::matrix.shape[0] + 1] += invtau_iso
        if sp.sparse.issparse(matrix):
            return sp.sparse.linalg.splu(matrix.tocsc()).solve(self.SMInstance.dedk_list)
        return sp.linalg.solve(matrix, self.SMInstance.dedk_list)

    def createAlpha(self):
        sm = self.SMInstance
        self.alpha = self._solve(sm.A_Bdependent + sm.A_Bindependent)

    def createSigma(self):
        self.sigma = self.current @ self.alpha  # GS/m
        self.areasum = np.sum(self.SMInstance.patcharealist)

    def rhozz(self, matrix, invtau_iso=0):
        """Return rho_zz in mOhm cm, optionally adding an isotropic rate."""
        sigma = self.current @ self._solve(matrix, invtau_iso)
        return np.linalg.inv(sigma)[2, 2] / 10_000

    def rhozz_at_field(self, B, invtau_iso=0):
        return self.rhozz(self.SMInstance.matrix_at_field(B), invtau_iso)

    def plotScatteringOut(self):
        dgdt_out_list = self.dgdt_out_list
        #creates a plot of scattering out rate vs angle
        import matplotlib.pyplot as plt
        fig= plt.figure(figsize=(11, 10))
        ax1 = fig.add_subplot(2, 3, 1)
        ax1_twin = ax1.twinx()
        ax2 = fig.add_subplot(2, 2, 2)
        ax3 = fig.add_subplot(2, 2, 3)
        ax4 = fig.add_subplot(2, 2, 4)

        #pick an orbit in the middle,start and halfway point of the FS
        orbit_numbers = [self.FSorbitsInstance.n_points//2,self.FSorbitsInstance.n_points//4,self.FSorbitsInstance.n_points//8,0]

        #reciprocal lattice vectors
        g1,g2,g3 = self.FSorbitsInstance.g1,self.FSorbitsInstance.g2,self.FSorbitsInstance.g3
        ax2.plot([-g1/2,g1/2,g1/2,-g1/2,-g1/2],[g2/2,g2/2,-g2/2,-g2/2,g2/2],color='black')
        ax4.plot([-g1/2,g1/2,g1/2,-g1/2,-g1/2],[g2/2,g2/2,-g2/2,-g2/2,g2/2],color='black')

        for id,orbit_num in enumerate(orbit_numbers):
            #iterate over this orbit and plot scattering rate
            for (j,state) in enumerate(self.FSorbitsInstance.FSorbits[orbit_num]):
                theta = np.arctan2(state[1],state[0])
                r = np.sqrt(state[1]**2 + state[0]**2) 
                dgdt_out = dgdt_out_list[self.Amatrixpositionlist[orbit_num,j]]
                dos = 1/np.linalg.norm(self.dedk_list,axis=1)[self.Amatrixpositionlist[orbit_num,j]]
                vz = -self.dedk_list[self.Amatrixpositionlist[orbit_num,j],2]

                ax1.scatter(theta,dgdt_out+self.invtau_iso,color=f"C{id}",s=5)
                ax1.scatter(theta,10+189.85506941378708*np.cos(2*theta)**12,color=f"black",s=5)
                ax1_twin.scatter(theta,vz,color=f"C{id+4}",s=5,marker="v")

                ax2.scatter(state[0],state[1],color=f"C{id}",s=5)
                ax3.scatter(theta,dos,color=f"C{id}",s=5)

            #plot space of all momentum transfers
            array_of_states = self.FSorbitsInstance.FSorbits[orbit_num]
            diff = array_of_states[:, None, :] - array_of_states[None, :, :] 
            diff = diff.reshape(-1, 3) #diff is state minus every other state
            diff[:,0] = diff[:,0] - g1*np.round(diff[:,0]/g1) #modulo reciprocal lattice
            diff[:,1] = diff[:,1] - g2*np.round(diff[:,1]/g2) #modulo reciprocal lattice
            ax4.scatter(diff[:, 0], diff[:, 1], color=f"C{id}", s=5)

            #now put contours of h_func on this
            x,y = np.meshgrid(np.linspace(-g1/2,g1/2,100),np.linspace(-g2/2,g2/2,100))
            z = np.vectorize(self.H_func)(x,y)
            print(z.shape)
            ax4.contour(x,y,z,levels=10)

        ax1.set_title("Scattering out rate")
        ax1.set_xlim(-np.pi/2,np.pi/2)
        ax1_twin.set_xlim(-np.pi/2,np.pi/2)
        ax1.plot(0,0)
        ax1_twin.set_ylim(-0.1,0.5)
        ax2.set_title("Fermi Surface")
        ax3.set_title("Density of states")
        ax3.set_xlim(-np.pi/2,np.pi/2)
        ax3.plot(0,0)

        fig.tight_layout()

