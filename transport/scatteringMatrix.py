import numpy as np
import scipy as sp
from time import time

# Numba is optional: the NumPy/SciPy implementation remains available with
# exactly the same quadrature and collision geometry.
try:
    from numba import njit, prange, get_num_threads, set_num_threads
except ImportError:
    njit = None


if njit is not None:
    @njit(cache=True, parallel=True, fastmath=False)
    def _ee_patch_integrate_compiled(coefficients, delta0, factor, energies, thermal, radius2):
        count, nt = len(delta0), thermal.shape[1]
        result = np.zeros((count, nt))
        for row in prange(count):
            a, b, c = coefficients[row, 0], coefficients[row, 1], coefficients[row, 2]
            if nt == 1:
                total = 0.0
                for j in range(energies.shape[1]):
                    mismatch = a*energies[0, j]+b*energies[1, j]+c*energies[2, j]+delta0[row]
                    h = radius2-mismatch*mismatch
                    if h > 0.0:
                        total += ((np.sqrt(h)*h)*h)*thermal[j, 0]
                result[row, 0] = factor[row]*total
            else:
                for j in range(energies.shape[1]):
                    mismatch = a*energies[0, j]+b*energies[1, j]+c*energies[2, j]+delta0[row]
                    h = radius2-mismatch*mismatch
                    if h > 0.0:
                        kernel = (np.sqrt(h)*h)*h
                        for t in range(nt):
                            result[row, t] += kernel*thermal[j, t]
                for t in range(nt):
                    result[row, t] *= factor[row]
        return result

    @njit(cache=True, parallel=True, fastmath=False)
    def _ee_patch_assemble_compiled(indptr, indices, data, correction, normal, coefficient,
                                     n, blocks, include_normal, include_umklapp):
        # Fixed, disjoint blocks make the reduction independent of thread count.
        # Each worker writes only into its own small matrix accumulators.
        gram = np.zeros((blocks, 2, n, n))
        cross = np.zeros((blocks, 2, n, 4))
        affine = np.zeros((blocks, 2, 4, 4))
        count = len(coefficient)
        for block in prange(blocks):
            for row in range(count*block//blocks, count*(block+1)//blocks):
                channel = 0 if normal[row] else 1
                if (channel == 0 and not include_normal) or (channel == 1 and not include_umklapp):
                    continue
                w = coefficient[row]
                if w == 0.0:
                    continue
                rootw = np.sqrt(w)
                for p in range(indptr[row], indptr[row+1]):
                    i = indices[p]
                    value = data[p]*rootw
                    for r in range(p, indptr[row+1]):
                        j = indices[r]
                        gram[block, channel, i, j] += value*(data[r]*rootw)
                    for a in range(4):
                        cross[block, channel, i, a] += data[p]*(w*correction[row, a])
                for a in range(4):
                    for b in range(4):
                        affine[block, channel, a, b] += correction[row, a]*(w*correction[row, b])
        return gram, cross, affine

def kronecker_delta(x,y,atol=1e-5):
    """Takes in two numbers and returns 1 if they are the same, 0 otherwise"""
    return np.isclose(x,y,atol=atol).astype(int)

class scatteringMatrix:
    """
    Inputs:
    dispersionInstance (object of type dispersion)
    fermiSurfaceInstance (object of type fermiSurface)

    Contains methods to calculate the Amatrix
    """
    def __init__(self,dispersionInstance,fermiSurfaceInstance):
        self.dispersionInstance = dispersionInstance
        self.fermiSurfaceInstance = fermiSurfaceInstance

    def createAmatrix_Bindependent_isotropic(self,invtau_iso):
        """
        Creates lists and functions used for the Amatrix calculations that are independent of the magnetic field and depend only on the isotropic (electron-electron) scattering rate
        Then populates an Amatrix with terms independent of the magnetic field
        """
        #n is the number of total points in our list, which is also the number of states in our Hilbert space,
        #and hence n x n is the size of our A matrix
        self.n = self.fermiSurfaceInstance.n_points*self.fermiSurfaceInstance.n_cuts
        self.invtau_iso = invtau_iso #isotropic scattering rate

        #create A matrix to populate with numbers:
        self.A_Bindependent = np.zeros((self.n,self.n))
        self._ee_added_matrix = None
        self.ee_constant_gauge_fixed = False

        #Amatrixpositionlist[i,j] or Amatrixposition(i,j) gives the row (or column) in self.A that corresponds to state self.orbitsInstance.orbitsEQS[i][j]
        self.Amatrixpositionlist = np.arange(0, self.fermiSurfaceInstance.n_points*self.fermiSurfaceInstance.n_cuts).reshape(self.fermiSurfaceInstance.n_points, self.fermiSurfaceInstance.n_cuts)

        #find state[i+1] - state[i-1] for states as you traverse an "in-plane" orbit, then compute their norms and unit vectors used to compute gradients
        deltaplist_inplane = []
        for orbit in self.fermiSurfaceInstance.FSorbits:
            orbit_plus1 = np.roll(orbit,-1,axis=0)
            orbit_minus1 = np.roll(orbit,1,axis=0)
            deltaplist_inplane.append(orbit_plus1 - orbit_minus1)
        deltaparray_inplane =   np.array([value for sublist in deltaplist_inplane for value in sublist]) #this can be simplified, fix later
        self.deltaparray_inplane_norms = np.linalg.norm(deltaparray_inplane,axis=1)
        self.deltaparray_inplane_unitvectors = deltaparray_inplane/self.deltaparray_inplane_norms[:,None]

        #find state[i+1] - state[i-1] for states as you traverse an "out of plane" orbit, then compute their norms and unit vectors used to compute gradients
        deltaplist_outofplane = []
        for id,orbit in enumerate(self.fermiSurfaceInstance.FSorbits):
            orbit_plus1 = self.fermiSurfaceInstance.FSorbits[(id+1)%len(self.fermiSurfaceInstance.FSorbits)]
            orbit_minus1 = self.fermiSurfaceInstance.FSorbits[(id-1)%len(self.fermiSurfaceInstance.FSorbits)]
            BZlength = (2*np.pi)/self.fermiSurfaceInstance.c
            deltaplist_outofplane.append((orbit_plus1 - orbit_minus1 + BZlength/2)%(BZlength) - (BZlength/2))
        deltaparray_outofplane =   np.array([value for sublist in deltaplist_outofplane for value in sublist]) #this can be simplified, fix later
        self.deltaparray_outofplane_norms = np.linalg.norm(deltaparray_outofplane,axis=1)
        self.deltaparray_outofplane_unitvectors = deltaparray_outofplane/self.deltaparray_outofplane_norms[:,None]

        #list of fermi surface areas associated with each point
        self.patcharealist = (self.deltaparray_inplane_norms*self.deltaparray_outofplane_norms)/4

        #list of in-plane fermi surface lengths associated with each point
        self.inplanelengthlist = self.deltaparray_inplane_norms/2

        #scattering out list used for diagnostic plot
        self.dgdt_out_list = np.zeros_like(self.patcharealist)

        #creates a list of states in the same order as they would appear in the double loop
        self.stateslist = np.array([state for orbit in self.fermiSurfaceInstance.FSorbits for state in orbit]) #stateslist[i] = ith state
        self.invtau_iso_list = np.ones(len(self.stateslist))*self.invtau_iso #invtau_iso_list[i] = isotropic scattering rate at state i
        self.dedk_list = np.transpose(self.dispersionInstance.dedk(np.transpose(self.stateslist))) #self.dedk_list[i] = dedk(self.stateslist[i])

        #now populate the Amatrix with B independent terms
        i=0 #i and j correspond to the ith orbit and jth state on that orbit that is being iterated
        for orbit in self.fermiSurfaceInstance.FSorbits:
            j=0
            for state in orbit:
                #diagonal term coming from scattering out
                Amatrixposition = self.Amatrixpositionlist[i,j]
                self.A_Bindependent[Amatrixposition,Amatrixposition] += self.invtau_iso_list[Amatrixposition]
                j+= 1
            i+= 1

    def create_Hfunc(self,scatteringmodel,delta_in_k,**kwargs):
        """
        Inputs:
        scatteringmodel (string corresponding to a function name from scattering_kernels.py)

        Creates a function self.H_func(k,k') that takes in k (3-vector) and k' (list of 3-vectors) and outputs a list of scattering matrix elements
        Each matrix element corresponds to a 3-vector in k'
        """
        self.delta_in_k = delta_in_k

        #import a scattering kernel h(deltak) that takes in deltak (list of 3-vectors) and outputs a list of scalars corresponding to the scattering matrix values
        import transport.scattering_kernels as scattering_kernels

        #reciprocal lattice vectors
        g = np.array([self.fermiSurfaceInstance.g1,self.fermiSurfaceInstance.g2,self.fermiSurfaceInstance.g3])

        def H_func(k,kprime): #should be vectorized in kprime
            deltak = k-kprime #array of 3-vectors if kprime is a 3-vec array

            #reducing deltak to its minimum value by accounting for periodic boundaries for the BZ
            deltak = deltak - np.round(deltak/g)*g #reduces deltak to its minimum value by accounting for periodic boundaries for the BZ
            
            kernel = getattr(scattering_kernels, scatteringmodel) #imports a function that takes deltak,g (list of reciprocal lattice vectors g1,g2,g3),**kwargs as input and outputs scattering matrix elements corresponding to each deltak
            h_func_val =  kernel(deltak,g,**kwargs)
            
            return np.nan_to_num(h_func_val, nan=0.0, posinf=0.0)

        self.H_func = H_func

    def createAmatrix_Bindependent_fwdscatter_out(self):
        """
            Creates lists and functions used for the Amatrix calculations that are independent of the magnetic field and depend only on the forward scattering
            Then populates an Amatrix with terms independent of the magnetic field
        """

        #first create the scattering out terms

        #i and j correspond to the ith orbit and jth state on that orbit that is being iterated
        for i,orbit in enumerate(self.fermiSurfaceInstance.FSorbits):
            for j,state in enumerate(orbit):
                #diagonal term coming from scattering out
                Amatrixposition = self.Amatrixpositionlist[i,j]
                
                if self.delta_in_k:
                    Hlist = self.H_func(state,self.stateslist)*kronecker_delta(state[2],self.stateslist[:,2]) #creates a list of H(k,k') where k is the state being iterated and k' are all the other states, but only if their kz are equal
                    dgdt_out = np.sum((Hlist*self.inplanelengthlist)/np.linalg.norm(self.dedk_list[:,:2],axis=1)) #dgdt_out = sum(inplanelength(k')*H(k,k')/dEdk(inplane k'))
                else:
                    Hlist = self.H_func(state,self.stateslist) #creates a list of H(k,k') where k is the state being iterated and k' are all the other states
                    dgdt_out = np.sum((Hlist*self.patcharealist)/np.linalg.norm(self.dedk_list,axis=1)) #dgdt_out = sum(patcharea(k')*H(k,k')/dEdk(k'))

                self.A_Bindependent[Amatrixposition,Amatrixposition] += dgdt_out
                self.dgdt_out_list[Amatrixposition] += (dgdt_out)


    def createAmatrix_Bindependent_fwdscatter_in(self):
        #now create scattering in terms
        #first iterate over row number of the Amatrix
        #i_row and j_row correspond to the ith orbit and jth state on that orbit that is being iterated, which corresponds to the Amatrix[i_row,j_row] row of the Amatrix
        for i_row,orbit_row in enumerate(self.fermiSurfaceInstance.FSorbits):
            for j_row,state_row in enumerate(orbit_row):
                Amatrixposition_row = self.Amatrixpositionlist[i_row,j_row] 

                if self.delta_in_k:
                    Hlist = self.H_func(state_row,self.stateslist)*kronecker_delta(state_row[2],self.stateslist[:,2]) #scattering term is only non-zero if both states have the same kz
                    row_to_add = (Hlist*self.inplanelengthlist)/np.linalg.norm(self.dedk_list[:,:2],axis=1) #computes the scattering in terms on this row of amatrix
                else:
                    Hlist = self.H_func(state_row,self.stateslist)
                    row_to_add = (Hlist*self.patcharealist)/np.linalg.norm(self.dedk_list,axis=1) #computes the scattering in terms on this row of amatrix
                    
                self.A_Bindependent[Amatrixposition_row,:] = self.A_Bindependent[Amatrixposition_row,:] - row_to_add #add this row to the A matrix

    def prepare_ee_mesh(self, reciprocal_lattice="lsco_bct"):
        """Prepare the existing FS mesh for a reduced electron-electron operator.

        Call createAmatrix_Bindependent_isotropic first (a zero isotropic rate is
        allowed). The FS must be a single positive radial graph about (0, 0),
        with the same ascending phi grid on >=3 uniformly spaced kz slices.

        reciprocal_lattice:
            'lsco_bct': gx=2*pi/a, gy=2*pi/b, gz=4*pi/c. Crossing an x or y
                boundary also shifts kz by gz/2. These are the symmetries of
                LSCOdispersion, not independent rectangular x/y translations.
            'rectangular': independent periods (g1,g2,g3), for periodic test
                bands. For a free-electron cylinder only normal collisions
                should be used: an artificial in-plane zone does not create
                physical Umklapp processes.

        The normalized lumped FS measure is patcharea/(|dedk|*BZvolume).
        It intentionally uses the same patch areas as createSigma. Existing
        nonorthogonal-area/field-derivative approximations are not changed.
        """
        if not hasattr(self, "stateslist"):
            raise RuntimeError("Initialize the isotropic matrix before the ee mesh.")
        if reciprocal_lattice not in ("lsco_bct", "rectangular"):
            raise ValueError("reciprocal_lattice must be 'lsco_bct' or 'rectangular'.")
        fs = self.fermiSurfaceInstance
        points = np.asarray(fs.FSorbits, dtype=float)
        if points.ndim != 3 or points.shape[2] != 3:
            raise ValueError("FSorbits must have shape (res_z, res_xy, 3).")
        nz, nphi, _ = points.shape
        if nz < 3 or nphi < 5:
            raise ValueError("The ee builder needs >=3 kz slices and >=5 phi points.")
        if points.reshape(-1, 3).shape != self.stateslist.shape or not np.allclose(
            points.reshape(-1, 3), self.stateslist, rtol=0, atol=1e-12
        ):
            raise ValueError("The FS changed; reinitialize the isotropic matrix.")
        periods = np.array([fs.g1, fs.g2, fs.g3], dtype=float)
        if np.any(~np.isfinite(points)) or np.any(~np.isfinite(periods)) or np.any(periods <= 0):
            raise ValueError("FS coordinates and reciprocal periods must be finite.")
        phi_grid = np.mod(np.arctan2(points[0, :, 1], points[0, :, 0]), 2*np.pi)
        # Roundoff at phi=0 must not put the first node at 2*pi.
        phi_grid[np.isclose(phi_grid, 2*np.pi, rtol=0, atol=1e-12)] = 0
        if np.any(np.diff(phi_grid) <= 0):
            raise ValueError("Angular nodes must be ordered increasingly in [0, 2*pi).")
        phi_all = np.arctan2(points[:, :, 1], points[:, :, 0])
        angle_error = np.angle(np.exp(1j*(phi_all - phi_grid[None, :])))
        if np.max(np.abs(angle_error)) > 1e-8:
            raise ValueError("All slices must share the same angular nodes.")
        z_grid = points[:, 0, 2]
        dz = periods[2]/nz
        if not np.allclose(points[:, :, 2], z_grid[:, None], rtol=0, atol=1e-10):
            raise ValueError("Each slice must have constant kz.")
        if not np.allclose(np.diff(z_grid), dz, rtol=1e-8, atol=1e-12):
            raise ValueError("kz slices must be uniform, without a duplicate endpoint.")
        if not np.isclose(z_grid[0], -periods[2]/2, rtol=0, atol=1e-10):
            raise ValueError("The first kz slice must be at -g3/2.")
        radii = np.linalg.norm(points[:, :, :2], axis=2)
        if np.any(radii <= 0):
            raise ValueError("The FS must be a positive radial graph.")
        if np.any(np.abs(points[:, :, :2]) > periods[None, None, :2]/2 + 1e-9):
            raise ValueError("This first builder requires a radial FS inside the x/y cell.")
        speed = np.linalg.norm(self.dedk_list, axis=1)
        areas = np.asarray(self.patcharealist, dtype=float)
        if (np.any(~np.isfinite(speed)) or np.any(speed <= 0)
                or np.any(~np.isfinite(areas)) or np.any(areas <= 0)):
            raise ValueError("Positive finite patch areas and nonzero FS gradients are required.")
        energies = self._ee_energy(points.reshape(-1, 3))
        if np.max(np.abs(energies)) > 1e-7:
            raise ValueError("FS nodes must satisfy |xi(k)| < 1e-7 eV.")
        self.ee_periods = periods
        self.ee_reciprocal_lattice = reciprocal_lattice
        self.ee_phi_grid = phi_grid
        self.ee_z0 = z_grid[0]
        self.ee_dz = dz
        self.ee_shape = (nz, nphi)
        self.ee_radii = radii.reshape(-1)
        self.ee_state_weights = areas/(speed*np.prod(periods))
        # An affine-precise extension of the nodal FS response into the thermal
        # shell reproduces 1,kx,ky,kz exactly. This is part of the interpolation,
        # not a projection of an already assembled matrix onto chosen null modes.
        polynomial = np.column_stack((np.ones(self.n), self.stateslist/periods))
        if np.linalg.matrix_rank(polynomial) != 4:
            raise ValueError("The FS nodes do not span the three momentum coordinates.")
        self.ee_affine_nodes = polynomial
        self.ee_affine_pinv = np.linalg.pinv(polynomial)
        if reciprocal_lattice == "lsco_bct":
            expected = 4*np.pi/self.dispersionInstance.c
            if not np.isclose(periods[2], expected, rtol=1e-9):
                raise ValueError("lsco_bct requires g3=4*pi/dispersion.c (doublefermisurface=True).")
            shifts = np.array([[periods[0], 0, periods[2]/2],
                               [0, periods[1], periods[2]/2],
                               [0, 0, periods[2]]])
            probes = self.stateslist[::max(1, self.n//16)]
            for shift in shifts:
                if not np.allclose(self._ee_energy(probes + shift), self._ee_energy(probes),
                                   rtol=0, atol=1e-8):
                    raise ValueError("Dispersion is not periodic under the specified BCT translations.")
        return self.ee_state_weights

    def _ee_energy(self, k):
        """Vectorized energies in eV; k has shape (...,3)."""
        k = np.asarray(k, dtype=float)
        value = self.dispersionInstance.en_numeric(k[..., 0], k[..., 1], k[..., 2])
        return np.broadcast_to(np.asarray(value, dtype=float), k.shape[:-1])

    def _ee_gradient(self, k):
        """Vectorized gradients in eV Angstrom, including scalar zero components."""
        k = np.asarray(k, dtype=float)
        values = self.dispersionInstance.dedk(k.T)
        return np.stack([np.broadcast_to(np.asarray(v, dtype=float), k.shape[:-1])
                         for v in values], axis=-1)

    def fold_ee_momenta(self, k):
        """Return canonical k and G, with input k = canonical k + G exactly.

        The representative cell is [-gx/2,gx/2) x [-gy/2,gy/2) x [-gz/2,gz/2).
        For BCT its face identifications include a half-period kz shift.
        """
        if not hasattr(self, "ee_periods"):
            raise RuntimeError("Call prepare_ee_mesh first.")
        k = np.asarray(k, dtype=float)
        g = self.ee_periods
        folded = k.copy()
        nx = np.floor(folded[..., 0]/g[0] + 0.5)
        ny = np.floor(folded[..., 1]/g[1] + 0.5)
        folded[..., 0] -= nx*g[0]
        folded[..., 1] -= ny*g[1]
        if self.ee_reciprocal_lattice == "lsco_bct":
            folded[..., 2] -= (nx + ny)*g[2]/2
        folded[..., 2] -= np.floor(folded[..., 2]/g[2] + 0.5)*g[2]
        return folded, k - folded

    def _ee_interpolation(self, k):
        """Four bilinear (phi,kz) nodal indices and weights per query point."""
        k = np.asarray(k, dtype=float)
        nz, nphi = self.ee_shape
        phi = np.mod(np.arctan2(k[:, 1], k[:, 0]), 2*np.pi)
        grid = self.ee_phi_grid
        left = np.searchsorted(grid, phi, side="right") - 1
        j0, j1 = left % nphi, (left + 1) % nphi
        p0 = grid[j0] - (left < 0)*2*np.pi
        p1 = grid[j1] + (left == nphi - 1)*2*np.pi
        fraction_phi = (phi - p0)/(p1 - p0)
        zindex = (k[:, 2] - self.ee_z0)/self.ee_dz
        bottom = np.floor(zindex).astype(np.int64)
        fraction_z = zindex - bottom
        i0, i1 = bottom % nz, (bottom + 1) % nz
        indices = np.column_stack((i0*nphi+j0, i0*nphi+j1, i1*nphi+j0, i1*nphi+j1))
        weights = np.column_stack(((1-fraction_z)*(1-fraction_phi),
                                   (1-fraction_z)*fraction_phi,
                                   fraction_z*(1-fraction_phi), fraction_z*fraction_phi))
        return indices, weights

    def _ee_refine_radii(self, radius, direction, z, target_energy):
        """Refine positive ray radii to a specified constant-energy surface."""
        radius = np.asarray(radius, dtype=float).copy()
        for _ in range(24):
            k = direction*radius[:, None]
            k[:, 2] = z
            error = self._ee_energy(k) - target_energy
            radial_gradient = np.sum(self._ee_gradient(k)*direction, axis=1)
            if (np.any(~np.isfinite(error)) or np.any(~np.isfinite(radial_gradient))
                    or np.any(radial_gradient <= 1e-10)):
                raise ValueError("Shell sampling requires a monotonic outward radial band gradient.")
            if np.max(np.abs(error)) < 1e-11:
                return radius, radial_gradient
            radius -= np.clip(error/radial_gradient, -0.2*radius, 0.2*radius)
        raise RuntimeError("Thermal-shell radius solve did not converge.")

    def _ee_shell_geometry(self, phi, z, kBT, window):
        """Exact radial limits of a constant-energy shell for the chosen rays."""
        direction = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(len(phi))))
        ray = direction.copy()
        ray[:, 2] = z
        idx, interpolation = self._ee_interpolation(ray)
        radius = np.sum(self.ee_radii[idx]*interpolation, axis=1)
        radius, radial_gradient = self._ee_refine_radii(radius, direction, z, 0.0)
        halfwidth = window*kBT/radial_gradient
        if np.any(halfwidth > 0.25*radius):
            raise ValueError("Thermal radial window is too wide for this FS reduction.")
        lower, _ = self._ee_refine_radii(radius-halfwidth, direction, z, -window*kBT)
        upper, _ = self._ee_refine_radii(radius+halfwidth, direction, z, window*kBT)
        return direction, lower, upper

    def _ee_sample_shell(self, samples, kBT, window):
        """Importance sample d^3k/BZvolume in a radial thermal shell.

        samples[:,0:3] are uniform phi, kz, and radial offset. Newton refinement
        solves xi(r*cos(phi),r*sin(phi),kz)=0 and the two shell boundaries.
        Actual energies and the exact cylindrical volume Jacobian are used.
        """
        phi = 2*np.pi*samples[:, 0]
        z = self.ee_z0 + self.ee_periods[2]*samples[:, 1]
        direction, lower, upper = self._ee_shell_geometry(phi, z, kBT, window)
        radius = lower + samples[:, 2]*(upper-lower)
        k = direction*radius[:, None]
        k[:, 2] = z
        energy = self._ee_energy(k)
        jacobian = 2*np.pi*self.ee_periods[2]*(upper-lower)*radius/np.prod(self.ee_periods)
        inside_cell = np.all((k >= -self.ee_periods/2) & (k < self.ee_periods/2), axis=1)
        valid = inside_cell & np.isfinite(energy) & (np.abs(energy) <= window*kBT)
        return k, energy, jacobian, valid

    def _ee_energy_root_events(self, samples, kBT, window, radial_panels):
        """Integrate delta(E1+E2-E3-E4) by solving for r3 on each sampled ray.

        Eight integration coordinates: phi1,z1,r1,phi2,z2,r2,phi3,z3.
        For every bracketed root, dr3*delta(dE) = 1/|d(dE)/dr3|.
        A panel scan finds sign-changing roots; increase radial_panels to check
        that close pairs of roots are resolved. Tangencies are measure-zero
        but nearby integrable singularities can require many more samples.
        """
        s1 = self._ee_sample_shell(samples[:, :3], kBT, window)
        s2 = self._ee_sample_shell(samples[:, 3:6], kBT, window)
        phi = 2*np.pi*samples[:, 6]
        z = self.ee_z0+self.ee_periods[2]*samples[:, 7]
        direction, lower, upper = self._ee_shell_geometry(phi, z, kBT, window)
        fraction = np.linspace(0, 1, radial_panels+1)
        radius = lower[:, None]+(upper-lower)[:, None]*fraction
        k3 = radius[:, :, None]*direction[:, None, :]
        k3[:, :, 2] = z[:, None]
        total_k = s1[0]+s2[0]
        k4, _ = self.fold_ee_momenta(total_k[:, None, :]-k3)
        total_e = s1[1]+s2[1]
        error = total_e[:, None]-self._ee_energy(k3)-self._ee_energy(k4)
        brackets = ((error[:, :-1] <= 0) & (error[:, 1:] > 0)) | ((error[:, :-1] > 0) & (error[:, 1:] <= 0))
        brackets &= (s1[3] & s2[3])[:, None]
        ray_index, panel = np.nonzero(brackets)
        if len(ray_index) == 0:
            return None
        left = radius[ray_index, panel].copy()
        right = radius[ray_index, panel+1].copy()
        left_error = error[ray_index, panel].copy()
        ray = direction[ray_index]
        zroot = z[ray_index]
        for _ in range(40):
            middle = 0.5*(left+right)
            third = middle[:, None]*ray
            third[:, 2] = zroot
            fourth, transfer = self.fold_ee_momenta(total_k[ray_index]-third)
            middle_error = total_e[ray_index]-self._ee_energy(third)-self._ee_energy(fourth)
            same_side = np.signbit(middle_error) == np.signbit(left_error)
            left = np.where(same_side, middle, left)
            left_error = np.where(same_side, middle_error, left_error)
            right = np.where(same_side, right, middle)
        # Re-evaluate at the final midpoint; no snapping to FS nodes occurs.
        radius_root = 0.5*(left+right)
        third = radius_root[:, None]*ray
        third[:, 2] = zroot
        fourth, transfer = self.fold_ee_momenta(total_k[ray_index]-third)
        energies = np.column_stack((s1[1][ray_index], s2[1][ray_index],
                                    self._ee_energy(third), self._ee_energy(fourth)))
        valid = np.all(np.abs(energies) <= window*kBT, axis=1)
        valid &= np.all((third >= -self.ee_periods/2) & (third < self.ee_periods/2), axis=1)
        derivative = np.abs(np.sum((self._ee_gradient(fourth)-self._ee_gradient(third))*ray, axis=1))
        if np.any(valid & (derivative < 1e-12)):
            raise RuntimeError("A degenerate energy root was encountered; the radial quadrature needs refinement.")
        if not np.any(valid):
            return None
        keep = ray_index[valid]
        momenta = [s1[0][keep], s2[0][keep], third[valid], fourth[valid]]
        radial_delta_jacobian = (2*np.pi*self.ee_periods[2]*radius_root[valid]
                                 / (np.prod(self.ee_periods)*derivative[valid]))
        measure = s1[2][keep]*s2[2][keep]*radial_delta_jacobian
        return momenta, energies[valid], transfer[valid], measure

    def _ee_event_interpolation(self, momenta, reciprocal_transfer):
        """Sparse four-leg response differences plus an affine shell correction.

        R(k) = local_weights + (p(k)-local_weights@P)@pinv(P),
        where P=[1,kx/gx,ky/gy,kz/gz] on the nodal mesh. Thus R(k)@P=p(k).
        For b=R1+R2-R3-R4, b@P=[0,Gx/gx,Gy/gy,Gz/gz]. This retains the
        exact normal-collision invariants despite off-grid thermal momenta.

        The affine extension is an explicit approximation of the energy
        dependence of psi; convergence of general modes must still be tested.
        """
        from scipy.sparse import csr_matrix
        count = len(momenta[0])
        columns, values = [], []
        for sign, k in zip((1, 1, -1, -1), momenta):
            idx, weights = self._ee_interpolation(k)
            columns.append(idx)
            values.append(sign*weights)
        columns = np.concatenate(columns, axis=1)
        values = np.concatenate(values, axis=1)
        row = np.repeat(np.arange(count), 16)
        local = csr_matrix((values.ravel(), (row, columns.ravel())), shape=(count, self.n))
        target = np.column_stack((np.zeros(count), reciprocal_transfer/self.ee_periods))
        correction = target - local @ self.ee_affine_nodes
        return local, correction

    def createAmatrix_Bindependent_ee(
        self, temperature_K, strength, *, n_samples=65536, seed=0,
        reciprocal_lattice="lsco_bct", include_normal=True, include_umklapp=True,
        energy_window_kBT=8.0, energy_broadening_kBT=0.25,
        integration="energy_roots", radial_panels=8, batch_size=2048, add_to_A=False,
    ):
        """Build an experimental reduced-FS electron-electron collision matrix.

        Outputs (dense, ps^-1): A_ee_normal, A_ee_umklapp, A_ee. Return A_ee.
        ee_diagnostics contains sampling statistics and conservation residuals.
        By default the existing A_Bindependent is NOT changed; use add_to_A=True
        or add_ee_to_A_Bindependent() after inspecting the result.

        Physics and normalization
        -------------------------
        xi is in eV, k in Angstrom^-1, temperature in K. 'strength' is a
        constant nonnegative collision prefactor in eV/ps when momentum
        measures are normalized as d^3k/BZvolume. Spin/exchange factors and
        Golden-rule constants are absorbed into this arbitrary prefactor.
        It is linear in the transition probability, NOT an amplitude or tau^-1.

        For each ordered triple k1,k2,k3, k4=fold(k1+k2-k3). In a lumped
        Galerkin discretization, M L = sum_events w b b^T, where
            w = strength/(4*kBT) * dmu1*dmu2*dmu3 * delta_eta(dE)
                * sqrt(F_forward*F_reverse),
            b = R(k1)+R(k2)-R(k3)-R(k4),
            M_ii = patcharea_i/(|dedk_i|*BZvolume).
        The symmetrized Pauli weight equals F_forward on the energy shell.
        This makes weighted symmetry, positivity and particle conservation
        structural properties. Normal events preserve all three momentum
        coordinates, while Umklapp events transfer G. No individual-kz delta
        is imposed. The reduced space has no independent energy-response mode.

        Numerical approximations
        ------------------------
        Default integration='energy_roots' samples two radial shells and a
        third phi,kz ray, solves energy conservation for every bracketed third
        radius, and includes 1/|d(E1+E2-E3-E4)/dr3|. k4 is fixed by exact
        momentum conservation. radial_panels controls the root-bracketing
        scan and needs convergence checks (close pairs may otherwise be missed).

        integration='gaussian' is an independent reference quadrature of three
        shells with a normalized energy delta Gaussian of width
        energy_broadening_kBT*kBT. It is much less efficient at low temperature.
        In both routes all four energies lie in +/-energy_window_kBT*kBT.
        Window, samples, seed, response mesh, and integration-specific controls
        require convergence before quantitative use. No T^2 law is imposed and
        there is no normalization by accepted-event counts.

        n_samples must be a power of two. Dense output uses O(N^2) memory;
        assembly uses sparse local interpolation plus rank-four corrections.
        The matrix is B independent and reusable throughout a field sweep.
        """
        from scipy.sparse import csr_matrix
        from scipy.special import log_expit
        from scipy.stats import qmc

        interaction=getattr(self,"_ee_interaction_config",None)
        if interaction is not None and not (interaction["kind"]=="builtin"
                and interaction["name"]=="constant" and interaction["parameters"]["amplitude"]==1):
            raise ValueError("Configured interaction requires createAmatrix_Bindependent_ee_patches; the stochastic reference supports the unit constant model only.")

        if not np.isfinite(temperature_K) or temperature_K < 0:
            raise ValueError("temperature_K must be finite and nonnegative.")
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and nonnegative.")
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 2 or n_samples & (n_samples - 1):
            raise ValueError("n_samples must be a power of two >=2.")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not include_normal and not include_umklapp:
            raise ValueError("Select normal collisions, Umklapp collisions, or both.")
        if not np.isfinite(energy_window_kBT) or energy_window_kBT <= 0:
            raise ValueError("energy_window_kBT must be positive and finite.")
        if not np.isfinite(energy_broadening_kBT) or energy_broadening_kBT <= 0:
            raise ValueError("energy_broadening_kBT must be positive and finite.")
        if integration not in ("energy_roots", "gaussian"):
            raise ValueError("integration must be 'energy_roots' or 'gaussian'.")
        if not isinstance(radial_panels, (int, np.integer)) or radial_panels < 2:
            raise ValueError("radial_panels must be an integer >=2.")
        self.prepare_ee_mesh(reciprocal_lattice)
        kb_eV_per_K = 8.617333262145e-5
        kBT = kb_eV_per_K*temperature_K
        eta = energy_broadening_kBT*kBT
        keys = ("normal", "umklapp")
        accumulators = {
            name: {"local": csr_matrix((self.n, self.n)),
                   "cross": np.zeros((self.n, 4)), "affine": np.zeros((4, 4)),
                   "events": 0, "sum_w": 0.0, "sum_w2": 0.0,
                   "sum_w_de2": 0.0, "sum_w_correction2": 0.0,
                   "momentum_loss_tensor": np.zeros((3, 3))}
            for name in keys
        }
        max_momentum_residual = 0.0
        max_energy_residual = 0.0
        total_shell_events = 0
        if temperature_K > 0 and strength > 0:
            dimension = 8 if integration == "energy_roots" else 9
            samples = qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(int(np.log2(n_samples)))
            for start in range(0, n_samples, batch_size):
                sample = samples[start:start+batch_size]
                if integration == "energy_roots":
                    events = self._ee_energy_root_events(sample, kBT, energy_window_kBT, radial_panels)
                    if events is None:
                        continue
                    momenta, energies, transfer, measure = events
                    k1, k2, k3, k4 = momenta
                    valid = np.ones(len(k1), dtype=bool)
                    log_delta = 0.0  # Energy delta already integrated analytically.
                else:
                    shell = [self._ee_sample_shell(sample[:, 3*i:3*i+3], kBT, energy_window_kBT)
                             for i in range(3)]
                    k1, k2, k3 = [item[0] for item in shell]
                    e1, e2, e3 = [item[1] for item in shell]
                    k4, transfer = self.fold_ee_momenta(k1+k2-k3)
                    e4 = self._ee_energy(k4)
                    valid = shell[0][3] & shell[1][3] & shell[2][3]
                    valid &= np.isfinite(e4) & (np.abs(e4) <= energy_window_kBT*kBT)
                    if not np.any(valid):
                        continue
                    energies = np.column_stack((e1, e2, e3, e4))
                    mismatch = e1+e2-e3-e4
                    log_delta = -0.5*(mismatch/eta)**2 - np.log(np.sqrt(2*np.pi)*eta)
                    measure = shell[0][2]*shell[1][2]*shell[2][2]
                total_shell_events += int(np.sum(valid))
                normal = np.all(np.abs(transfer/self.ee_periods) < 1e-10, axis=1)
                mismatch = energies[:, 0]+energies[:, 1]-energies[:, 2]-energies[:, 3]
                max_energy_residual = max(max_energy_residual, float(np.max(np.abs(mismatch[valid]))))
                x = energies/kBT
                log_pauli = 0.5*np.sum(log_expit(x)+log_expit(-x), axis=1)
                weights = (strength/(4*kBT*n_samples))*measure*np.exp(log_pauli+log_delta)
                residual = k1+k2-k3-k4-transfer
                max_momentum_residual = max(max_momentum_residual, float(np.max(np.abs(residual))))
                for name, enabled, select in (("normal", include_normal, normal),
                                               ("umklapp", include_umklapp, ~normal)):
                    if not enabled:
                        continue
                    mask = valid & select & (weights > 0) & np.isfinite(weights)
                    if not np.any(mask):
                        continue
                    w = weights[mask]
                    local, correction = self._ee_event_interpolation(
                        [k[mask] for k in (k1, k2, k3, k4)], transfer[mask])
                    acc = accumulators[name]
                    weighted_local = local.multiply(np.sqrt(w)[:, None]).tocsr()
                    acc["local"] = acc["local"] + weighted_local.T @ weighted_local
                    acc["cross"] += local.T @ (w[:, None]*correction)
                    acc["affine"] += correction.T @ (w[:, None]*correction)
                    acc["events"] += len(w)
                    acc["sum_w"] += float(np.sum(w))
                    acc["sum_w2"] += float(np.sum(w*w))
                    acc["sum_w_de2"] += float(np.sum(w*mismatch[mask]**2))
                    acc["sum_w_correction2"] += float(np.sum(w*np.sum(correction**2, axis=1)))
                    acc["momentum_loss_tensor"] += transfer[mask].T @ (w[:, None]*transfer[mask])

        matrices = {}
        statistics = {}
        q = self.ee_affine_pinv
        for name in keys:
            acc = accumulators[name]
            cross = acc["cross"] @ q
            weighted_matrix = acc["local"].toarray() + cross + cross.T + q.T @ acc["affine"] @ q
            weighted_matrix = 0.5*(weighted_matrix + weighted_matrix.T)
            matrices[name] = weighted_matrix/self.ee_state_weights[:, None]
            weight_sum = acc["sum_w"]
            statistics[name] = {
                "events": acc["events"],
                "effective_weighted_events": weight_sum**2/acc["sum_w2"] if acc["sum_w2"] else 0.0,
                "weighted_energy_mismatch_rms_eV": np.sqrt(acc["sum_w_de2"]/weight_sum) if weight_sum else 0.0,
                "affine_interpolation_defect_rms": np.sqrt(acc["sum_w_correction2"]/weight_sum) if weight_sum else 0.0,
                "weighted_momentum_loss_tensor": acc["momentum_loss_tensor"].tolist(),
            }
        self.A_ee_normal = matrices["normal"]
        self.A_ee_umklapp = matrices["umklapp"]
        self.A_ee = self.A_ee_normal + self.A_ee_umklapp
        self.ee_diagnostics = {
            "temperature_K": float(temperature_K), "strength_eV_per_ps": float(strength),
            "n_samples": int(n_samples), "seed": seed,
            "reciprocal_lattice": reciprocal_lattice,
            "energy_window_kBT": float(energy_window_kBT),
            "energy_broadening_kBT": float(energy_broadening_kBT),
            "integration": integration, "radial_panels": int(radial_panels),
            "include_normal": bool(include_normal), "include_umklapp": bool(include_umklapp),
            "shell_events": total_shell_events,
            "integration_status": ("zero_temperature_or_strength" if temperature_K == 0 or strength == 0
                                   else "sampled_not_converged" if any(statistics[k]["events"] for k in keys)
                                   else "no_resolved_events"),
            "max_momentum_residual_inverse_Angstrom": max_momentum_residual,
            "max_energy_residual_eV": max_energy_residual,
            **statistics,
        }
        self.ee_diagnostics.update(self.diagnose_ee_matrix())
        if add_to_A:
            self.add_ee_to_A_Bindependent()
        return self.A_ee

    @staticmethod
    def _ee_plane_slice(delta, normal_squared, dimension=6):
        """Integral of delta(delta+a.x) over a unit-volume D-ball.

        The ball replaces [-1/2,1/2]^D, as in the equal-volume hypersphere
        approximation in Thuillier et al., Supplemental Appendix C. Its
        hyperplane slice includes the essential 1/|a| delta Jacobian.
        """
        from scipy.special import gamma
        volume_d = np.pi**(dimension/2)/gamma(1+dimension/2)
        volume_slice = np.pi**((dimension-1)/2)/gamma(1+(dimension-1)/2)
        radius_squared = volume_d**(-2/dimension)
        return (volume_slice*np.maximum(radius_squared-delta*delta/normal_squared, 0)
                **((dimension-1)/2)/np.sqrt(normal_squared))

    def create_ee_patch_mesh(
        self, mesh_temperature_K=20.0, *, n_phi=32, n_kz=8,
        energy_window_kBT=16.0, reciprocal_lattice="lsco_bct",
        use_symmetry=True, angular_clustering=0.2, response_point="center", batch_size=16384,
    ):
        """Precompute a deterministic reduced-FS collision geometry table.

        This experimental method is a 3D, projected adaptation of Thuillier et al. Appendix C,
        NOT a literal implementation of their full energy-resolved 2D matrix.
        For fixed three energies, the six remaining phi/kz patch coordinates
        are integrated using a linearized energy hyperplane and equal-volume
        6-ball. The three energy integrals are left explicit for subsequent
        deterministic quadrature with the PHYSICAL temperature.

        Local radial dispersion and Jacobians are linearized about the FS.
        The response is represented by the existing affine-precise FS basis,
        evaluated at patch centers by default. An optional plane-centroid
        assignment is available as an approximation diagnostic. All three
        components of total momentum are conserved modulo the chosen lattice.
        Positive event assembly preserves number and normal momentum modes.

        mesh_temperature_K sets only the full energy-window width
        W=energy_window_kBT*kB*mesh_temperature_K. It is independent of physical
        temperature. Rebuild on changes of band, response mesh, or geometry
        settings. It does not need rebuilding for strength, B, or physical T
        within a converged window. No T^2 law is inserted.

        use_symmetry computes one quadrant of the first-leg grid, then SUMS
        its four C4-rotated operators. The other two angular grids are staggered
        to avoid exact collinear degeneracies of a first-order plane expansion.
        No samples or random seeds are used.
        """
        from time import perf_counter
        from scipy.sparse import csr_matrix, vstack
        if not np.isfinite(mesh_temperature_K) or mesh_temperature_K <= 0:
            raise ValueError("mesh_temperature_K must be positive and finite.")
        if not np.isfinite(energy_window_kBT) or energy_window_kBT <= 0:
            raise ValueError("energy_window_kBT must be positive and finite.")
        if not isinstance(n_phi, (int, np.integer)) or n_phi < 8 or n_phi % 4:
            raise ValueError("n_phi must be a multiple of four >=8.")
        if not isinstance(n_kz, (int, np.integer)) or n_kz < 3:
            raise ValueError("n_kz must be an integer >=3.")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not np.isfinite(angular_clustering) or not 0 <= angular_clustering < .25:
            raise ValueError("angular_clustering must lie in [0, 0.25).")
        if response_point not in ("center", "plane"):
            raise ValueError("response_point must be 'center' or 'plane'.")
        self.prepare_ee_mesh(reciprocal_lattice)
        if use_symmetry and self.ee_shape[1] % 4:
            raise ValueError("C4 reconstruction requires a response angular grid divisible by four.")
        start = perf_counter()
        kB = 8.617333262145e-5
        emax = .5*energy_window_kBT*kB*mesh_temperature_K
        dphi, dz = 2*np.pi/n_phi, self.ee_periods[2]/n_kz
        legs = []
        for offset,zoffset in zip((.5, .5+1/3, .5+2/3),(.37,.61,.83)):
            parameter = np.tile((np.arange(n_phi)+offset)*dphi, n_kz)
            phi = parameter-angular_clustering*np.sin(4*parameter)
            phi_width=dphi*(1-4*angular_clustering*np.cos(4*parameter))
            z = np.repeat(-self.ee_periods[2]/2+(np.arange(n_kz)+zoffset)*dz, n_phi)
            direction, _, _ = self._ee_shell_geometry(phi, z, kB*mesh_temperature_K, energy_window_kBT/2)
            ray = direction.copy(); ray[:, 2] = z
            indices, weights = self._ee_interpolation(ray)
            seed_radius = np.sum(self.ee_radii[indices]*weights, axis=1)
            radius, radial_gradient = self._ee_refine_radii(seed_radius, direction, z, 0.0)
            k = direction*radius[:, None]; k[:, 2] = z
            grad = self._ee_gradient(k)
            radial = direction/radial_gradient[:, None]
            raw_phi = radius[:, None]*np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(len(phi))))
            tangent_phi = raw_phi-direction*(np.sum(grad*raw_phi, axis=1)/radial_gradient)[:, None]
            tangent_z = np.tile([0.,0.,1.], (len(phi),1))-direction*(grad[:,2]/radial_gradient)[:,None]
            tangents = np.stack((phi_width[:,None]*tangent_phi, dz*tangent_z), axis=-1)
            jacobian = radius/radial_gradient*phi_width*dz/np.prod(self.ee_periods)
            legs.append((k, radial, tangents, jacobian))
        if response_point == "center":
            # Three of the four interpolation queries repeat the same leg
            # nodes in every triple. Fold and evaluate those nodes only once.
            leg_points = [self.fold_ee_momenta(leg[0])[0] for leg in legs]
            leg_interpolation = [self._ee_interpolation(k) for k in leg_points]
            leg_energies = [self._ee_energy(k) for k in leg_points]
        size = n_phi*n_kz
        first = np.arange(size).reshape(n_kz,n_phi)
        first = first[:, :n_phi//4].ravel() if use_symmetry else first.ravel()
        lists = {key:[] for key in ("delta", "coefficients", "normal2", "measure", "normal", "correction", "energy_error")}
        # Compact event identities let static interactions reconstruct the
        # four momenta later without storing an R x 4 x 3 momentum tensor.
        event_context = []
        sparse = []
        total = len(first)*size*size
        candidate_count = 0
        for begin in range(0,total,batch_size):
            index = np.arange(begin,min(begin+batch_size,total),dtype=np.int64)
            i = first[index//(size*size)]; j=(index//size)%size; m=index%size
            ks = [legs[0][0][i], legs[1][0][j], legs[2][0][m]]
            k4, _ = self.fold_ee_momenta(ks[0]+ks[1]-ks[2])
            e4 = self._ee_energy(k4); g4 = self._ee_gradient(k4)
            coefficients = np.column_stack((1-np.sum(g4*legs[0][1][i],axis=1),
                                             1-np.sum(g4*legs[1][1][j],axis=1),
                                            -1+np.sum(g4*legs[2][1][m],axis=1)))
            angular = np.concatenate((-np.einsum('nk,nkj->nj',g4,legs[0][2][i]),
                                      -np.einsum('nk,nkj->nj',g4,legs[1][2][j]),
                                       np.einsum('nk,nkj->nj',g4,legs[2][2][m])),axis=1)
            normal2 = np.sum(angular*angular,axis=1)
            # The unit-volume 6-ball has radius R. Bound the entire energy cube
            # to discard cells whose plane cannot intersect for any energy node.
            from scipy.special import gamma
            radius_ball=(gamma(4)/np.pi**3)**(1/6)
            valid = np.abs(e4) <= radius_ball*np.sqrt(normal2)+emax*np.sum(np.abs(coefficients),axis=1)
            if not np.any(valid):
                continue
            if np.any(valid & (normal2 < 1e-24)):
                raise RuntimeError("A contributing angular energy plane is degenerate; refine/change the patch mesh.")
            i,j,m=i[valid],j[valid],m[valid]
            ks=[k[valid].copy() for k in ks]
            e4=e4[valid]; angular=angular[valid]; normal2=normal2[valid]
            coefficients=coefficients[valid]
            # Representative centroid of the zero-energy plane; clipped to the
            # ball for cells that contribute only away from zero energy.
            if response_point == "center":
                ks = [leg_points[0][i], leg_points[1][j], leg_points[2][m]]
            else:
                displacement=np.clip(e4,-radius_ball*np.sqrt(normal2),radius_ball*np.sqrt(normal2))/normal2
                centroid=angular*displacement[:,None]
                for leg, inds in enumerate((i,j,m)):
                    ks[leg] += np.einsum('nkj,nj->nk',legs[leg][2][inds],centroid[:,2*leg:2*leg+2])
                    ks[leg], _ = self.fold_ee_momenta(ks[leg])
            fourth, transfer = self.fold_ee_momenta(ks[0]+ks[1]-ks[2])
            if response_point == "center":
                fourth_indices, fourth_weights = self._ee_interpolation(fourth)
                columns = np.concatenate([leg_interpolation[0][0][i], leg_interpolation[1][0][j],
                                          leg_interpolation[2][0][m], fourth_indices], axis=1)
                weights = np.concatenate([leg_interpolation[0][1][i], leg_interpolation[1][1][j],
                                          -leg_interpolation[2][1][m], -fourth_weights], axis=1)
                local = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(i)),16),columns.ravel())),
                                   shape=(len(i),self.n))
                target = np.column_stack((np.zeros(len(i)), transfer/self.ee_periods))
                correction = target-local@self.ee_affine_nodes
                energy_error = leg_energies[0][i]+leg_energies[1][j]-leg_energies[2][m]-self._ee_energy(fourth)
            else:
                local, correction = self._ee_event_interpolation(ks+[fourth],transfer)
                energy_error = self._ee_energy(ks[0])+self._ee_energy(ks[1])-self._ee_energy(ks[2])-self._ee_energy(fourth)
            sparse.append(local)
            event_context.append(np.column_stack((i,j,m)).astype(np.int32) if response_point == "center"
                                 else np.stack(ks,axis=1))
            values = {"delta":-e4,"coefficients":coefficients,"normal2":normal2,
                      "measure":legs[0][3][i]*legs[1][3][j]*legs[2][3][m],
                      "normal":np.all(np.abs(transfer/self.ee_periods)<1e-10,axis=1),
                      "correction":correction,
                      "energy_error":energy_error}
            for key,value in values.items():
                lists[key].append(value)
            candidate_count += len(e4)
        if not sparse:
            raise RuntimeError("No contributing collision patches; check mesh settings.")
        self.ee_patch_geometry={key:np.concatenate(value,axis=0) for key,value in lists.items()}
        self.ee_patch_geometry["local"]=vstack(sparse,format="csr")
        if response_point == "center":
            self.ee_patch_geometry["leg_nodes"] = np.stack(leg_points)
            self.ee_patch_geometry["event_indices"] = np.concatenate(event_context)
        else:
            self.ee_patch_geometry["event_points"] = np.concatenate(event_context)
        self.ee_patch_settings={"mesh_temperature_K":float(mesh_temperature_K),"n_phi":int(n_phi),
                                "geometry_version":2,"sphere_dimension":6,
                                "angular_offsets":[.5,.5+1/3,.5+2/3],"kz_offsets":[.37,.61,.83],
                                "n_kz":int(n_kz),"energy_window_kBT":float(energy_window_kBT),
                                "energy_halfwidth_eV":float(emax),"reciprocal_lattice":reciprocal_lattice,
                                "use_symmetry":bool(use_symmetry),"candidate_triples":int(total),
                                "angular_clustering":float(angular_clustering),
                                "response_point":response_point,
                                "retained_triples":int(candidate_count),"seconds":perf_counter()-start}
        self._ee_patch_response_snapshot=(self.stateslist.copy(),self.dedk_list.copy(),self.patcharealist.copy())
        self._ee_patch_runtime_cache = None
        self._ee_patch_result_cache = None
        self._ee_patch_interaction_cache = None
        return self.ee_patch_settings

    def save_ee_patch_mesh(self, filename):
        """Save deterministic collision geometry, without pickle or thermal weights."""
        import json
        if not hasattr(self,"ee_patch_geometry"):
            raise RuntimeError("Build collision geometry before saving it.")
        values={key:value for key,value in self.ee_patch_geometry.items() if key!="local"}
        local=self.ee_patch_geometry["local"]
        values.update(local_data=local.data,local_indices=local.indices,local_indptr=local.indptr,
                      local_shape=np.array(local.shape),settings_json=np.array(json.dumps(self.ee_patch_settings)),
                      response_states=self.stateslist,response_gradients=self.dedk_list,response_areas=self.patcharealist)
        np.savez_compressed(filename,**values)

    def load_ee_patch_mesh(self, filename):
        """Load saved geometry after validating the current band/response mesh."""
        import json
        from scipy.sparse import csr_matrix
        with np.load(filename,allow_pickle=False) as values:
            settings=json.loads(str(values["settings_json"]))
            if settings.get("geometry_version") not in (1,2):
                raise ValueError("Unsupported collision-geometry file version; rebuild it.")
            self.prepare_ee_mesh(settings["reciprocal_lattice"])
            for key,current in (("response_states",self.stateslist),("response_gradients",self.dedk_list),
                                ("response_areas",self.patcharealist)):
                if values[key].shape!=current.shape or not np.allclose(values[key],current,rtol=1e-7,atol=1e-10):
                    raise ValueError("Saved geometry does not match the current band and response mesh.")
            keys=("delta","coefficients","normal2","measure","normal","correction","energy_error")
            geometry={key:values[key].copy() for key in keys}
            if settings["geometry_version"] == 2:
                context_keys = (("leg_nodes","event_indices") if settings["response_point"] == "center"
                                else ("event_points",))
                for key in context_keys:
                    geometry[key] = values[key].copy()
            geometry["local"]=csr_matrix((values['local_data'].copy(),values['local_indices'].copy(),
                                           values['local_indptr'].copy()),shape=tuple(values['local_shape']))
        self.ee_patch_geometry=geometry;self.ee_patch_settings=settings
        self._ee_patch_response_snapshot=(self.stateslist.copy(),self.dedk_list.copy(),self.patcharealist.copy())
        self._ee_patch_runtime_cache = None
        self._ee_patch_result_cache = None
        self._ee_patch_interaction_cache = None
        return settings

    def set_ee_interaction(self, interaction="constant", *, probability=None, **parameters):
        """Select a STATIC interaction for the deterministic ee builder.

        Built-ins: constant; screened_coulomb (2D by default, dimensions=3
        selects normalized Yukawa); gaussian; extended_hubbard. q_screen and
        q_width are in inverse Angstrom. amplitude is dimensionless, and
        strength keeps its existing meaning as a transition-probability scale.

        A callable interaction(q, **parameters) returns a scalar density
        interaction AMPLITUDE for q.shape=(events,3), using nearest-image
        reciprocal-periodic q. Direct and exchange amplitudes are combined as
        (|D|^2+|X|^2+|D-X|^2)/2 for unpolarized spin-1/2 electrons. Thus a
        unit constant amplitude reproduces the previous strength convention.

        Alternatively probability(k1,k2,k3,k4,**parameters) returns an already
        spin-summed/averaged nonnegative probability shape. Its momenta are
        canonical Bloch momenta, in inverse Angstrom. No further squaring or
        spin factors are applied. Callbacks must be static, reciprocal, and
        identical-particle symmetric. Reduced geometry additionally needs C4.

        Call this setter again after changing callback parameters/closure state
        to invalidate its cached event weights. It does not rebuild geometry.
        The stochastic reference builder retains its original constant model.
        """
        if probability is not None:
            if interaction != "constant" or not callable(probability):
                raise ValueError("Pass probability=callable without another interaction model.")
            kind,name,function="probability",getattr(probability,"__name__","custom_probability"),probability
        elif callable(interaction):
            kind,name,function="potential",getattr(interaction,"__name__","custom_potential"),interaction
        elif isinstance(interaction,str):
            aliases={"screened_coulomb_2d":2,"screened_coulomb_3d":3}
            if interaction in aliases:
                parameters.setdefault("dimensions",aliases[interaction]);interaction="screened_coulomb"
            if interaction not in ("constant","screened_coulomb","gaussian","extended_hubbard"):
                raise ValueError("Unknown ee interaction model.")
            kind,name,function="builtin",interaction,None
        else:
            raise ValueError("interaction must be a model name or a callable amplitude.")
        params=dict(parameters)
        if kind=="builtin":
            allowed={"constant":{"amplitude"},"screened_coulomb":{"amplitude","q_screen","dimensions"},
                     "gaussian":{"amplitude","q_width","dimensions"},
                     "extended_hubbard":{"amplitude","nearest_neighbor"}}[name]
            if set(params)-allowed:
                raise ValueError("Unexpected interaction parameters: "+", ".join(sorted(set(params)-allowed)))
            amplitude=complex(params.get("amplitude",1.0))
            if not np.isfinite(amplitude):raise ValueError("amplitude must be finite.")
            params["amplitude"]=amplitude
            if name in ("screened_coulomb","gaussian"):
                dimensions=params.get("dimensions",2)
                if dimensions not in (2,3):raise ValueError("dimensions must be 2 or 3.")
                params["dimensions"]=int(dimensions)
                key="q_screen" if name=="screened_coulomb" else "q_width"
                value=float(params.get(key,0.2))
                if not np.isfinite(value) or value<=0:raise ValueError(key+" must be positive and finite.")
                params[key]=value
            if name=="extended_hubbard":
                value=float(params.get("nearest_neighbor",0.0))
                if not np.isfinite(value):raise ValueError("nearest_neighbor must be finite.")
                params["nearest_neighbor"]=value
        self._ee_interaction_revision=getattr(self,"_ee_interaction_revision",0)+1
        self._ee_interaction_config={"kind":kind,"name":name,"function":function,"parameters":params}
        self._ee_patch_interaction_cache=None
        self._ee_patch_result_cache=None
        return self._ee_interaction_description()

    def _ee_interaction_description(self):
        config=getattr(self,"_ee_interaction_config",None)
        if config is None:
            return {"kind":"builtin","name":"constant","parameters":{"amplitude":1.0},
                    "static":True,"normalization":"unit constant amplitude gives unit probability"}
        params={}
        for key,value in config["parameters"].items():
            if isinstance(value,complex):value=value.real if value.imag==0 else [value.real,value.imag]
            elif isinstance(value,np.generic):value=value.item()
            elif not isinstance(value,(str,int,float,bool,type(None))):value=repr(value)
            params[key]=value
        return {"kind":config["kind"],"name":config["name"],"parameters":params,
                "static":True,"normalization":"unit constant amplitude gives unit probability"}

    def ee_transfer_vector(self, q):
        """Nearest reciprocal-image vector for the actual 3D reciprocal lattice.

        Includes the half-kz shifts of LSCO's BCT lattice. This defines a
        periodic phenomenological interaction; no microscopic orbital form
        factors or reciprocal-vector-dependent Coulomb matrix are inferred.
        """
        if not hasattr(self,"ee_periods"):self.prepare_ee_mesh()
        q=np.asarray(q,dtype=float)
        if q.ndim<1 or q.shape[-1]!=3 or np.any(~np.isfinite(q)):
            raise ValueError("Momentum transfers must be finite with last dimension 3.")
        folded,_=self.fold_ee_momenta(q)
        if self.ee_reciprocal_lattice!="lsco_bct":return folded
        best=folded.copy();minimum=np.sum(best*best,axis=-1)
        gx,gy,gz=self.ee_periods
        for nx in (-1,0,1):
            for ny in (-1,0,1):
                candidate=folded.copy()
                candidate[...,0]-=nx*gx;candidate[...,1]-=ny*gy
                candidate[...,2]-=(nx+ny)*gz/2
                candidate[...,2]-=np.floor(candidate[...,2]/gz+.5)*gz
                norm=np.sum(candidate*candidate,axis=-1)
                mask=norm<minimum
                best=np.where(mask[...,None],candidate,best);minimum=np.minimum(norm,minimum)
        return best

    def ee_transfer_norm(self, q, dimensions=2):
        """Periodic transfer norm (inverse Angstrom); 2D ignores qz, not its exchange."""
        if dimensions not in (2,3):raise ValueError("dimensions must be 2 or 3.")
        if dimensions==3:return np.linalg.norm(self.ee_transfer_vector(q),axis=-1)
        if not hasattr(self,"ee_periods"):self.prepare_ee_mesh()
        q=np.asarray(q,dtype=float)
        if q.ndim<1 or q.shape[-1]!=3 or np.any(~np.isfinite(q)):
            raise ValueError("Momentum transfers must be finite with last dimension 3.")
        xy=q[...,:2]-np.floor(q[...,:2]/self.ee_periods[:2]+.5)*self.ee_periods[:2]
        return np.linalg.norm(xy,axis=-1)

    @staticmethod
    def _ee_interaction_values(values,count,probability=False):
        try:values=np.broadcast_to(np.asarray(values),(count,))
        except ValueError as error:
            raise ValueError("Interaction callback must return a scalar or one value per event.") from error
        if np.any(~np.isfinite(values)):
            raise ValueError("Interaction callback returned a non-finite value.")
        if probability:
            if np.iscomplexobj(values) and np.any(values.imag!=0):
                raise ValueError("A probability callback must return real values.")
            values=np.asarray(values.real,dtype=float)
            if np.any(values<0):raise ValueError("Interaction probabilities must be nonnegative.")
        return values

    def _ee_event_probability(self, momenta, config):
        count=len(momenta[0]);kind,name,params=config["kind"],config["name"],config["parameters"]
        if kind=="probability":
            readonly=[]
            for k in momenta:
                view=k.view();view.flags.writeable=False;readonly.append(view)
            return self._ee_interaction_values(config["function"](*readonly,**params),count,True)
        amplitudes=[]
        for outgoing in (momenta[2],momenta[3]):
            q=outgoing-momenta[0]
            if kind=="potential":
                value=config["function"](self.ee_transfer_vector(q),**params)
            elif name=="screened_coulomb":
                norm=self.ee_transfer_norm(q,params["dimensions"]);screen=params["q_screen"]
                with np.errstate(over="ignore"):
                    value=(screen/(norm+screen) if params["dimensions"]==2 else 1/(1+(norm/screen)**2))
                value=params["amplitude"]*value
            elif name=="gaussian":
                norm=self.ee_transfer_norm(q,params["dimensions"])
                value=params["amplitude"]*np.exp(-.5*(norm/params["q_width"])**2)
            elif name=="extended_hubbard":
                a,b=self.dispersionInstance.a,self.dispersionInstance.b
                value=params["amplitude"]*(1+2*params["nearest_neighbor"]*(np.cos(a*q[:,0])+np.cos(b*q[:,1])))
            else:
                value=params["amplitude"]
            amplitudes.append(self._ee_interaction_values(value,count))
        direct,exchange=amplitudes
        # Positive form of |D|^2+|X|^2-Re(D X*), normalized to W(1,1)=1.
        value=.5*(np.abs(direct)**2+np.abs(exchange)**2+np.abs(direct-exchange)**2)
        return self._ee_interaction_values(value,count,True)

    def _ee_patch_interaction(self, batch_size=16384):
        """Cache one static, nonnegative event weight and validate callback symmetries."""
        from time import perf_counter
        start=perf_counter();g=self.ee_patch_geometry
        revision=getattr(self,"_ee_interaction_revision",0)
        cached=getattr(self,"_ee_patch_interaction_cache",None)
        if cached is not None and cached[0] is g and cached[1]==revision:
            return cached[2],dict(cached[3]),0.0
        config=getattr(self,"_ee_interaction_config",None)
        description=self._ee_interaction_description()
        if config is None or (config["kind"]=="builtin" and config["name"]=="constant"):
            weight=1.0 if config is None else float(abs(config["parameters"]["amplitude"])**2)
            if not np.isfinite(weight):raise ValueError("Interaction amplitude squared is not finite.")
            description.update(probability_min=weight,probability_max=weight,
                               crystal_symmetrization_allowed=True)
        else:
            if not ("event_indices" in g or "event_points" in g):
                raise ValueError("This geometry cache has no collision momenta. Rebuild with create_ee_patch_mesh for a nonconstant interaction.")
            weight=np.empty(len(g["delta"]));c4=mirror=zmirror=True
            custom=config["kind"]!="builtin"
            for begin in range(0,len(weight),batch_size):
                end=min(begin+batch_size,len(weight))
                if "event_indices" in g:
                    ids=g["event_indices"][begin:end]
                    points=[g["leg_nodes"][leg,ids[:,leg]] for leg in range(3)]
                else:
                    points=[g["event_points"][begin:end,leg] for leg in range(3)]
                fourth,_=self.fold_ee_momenta(points[0]+points[1]-points[2]);points.append(fourth)
                value=self._ee_event_probability(points,config);weight[begin:end]=value
                if custom:
                    def agrees(other):
                        scale=max(float(np.max(np.abs(value))),float(np.max(np.abs(other))),1e-300)
                        return np.allclose(value,other,rtol=2e-10,atol=scale*1e-12)
                    for permutation in ((1,0,2,3),(0,1,3,2),(2,3,0,1)):
                        if not agrees(self._ee_event_probability([points[i] for i in permutation],config)):
                            raise ValueError("Interaction probability must be reciprocal and symmetric under incoming/outgoing particle exchange.")
                    rotated=[np.column_stack((-k[:,1],k[:,0],k[:,2])) for k in points]
                    c4=c4 and agrees(self._ee_event_probability(rotated,config))
                    mirror=mirror and agrees(self._ee_event_probability([k*np.array([-1,1,1]) for k in points],config))
                    zmirror=zmirror and agrees(self._ee_event_probability([k*np.array([1,1,-1]) for k in points],config))
                    if self.ee_patch_settings["use_symmetry"] and not c4:
                        raise ValueError("Interaction breaks C4 symmetry. Rebuild geometry with use_symmetry=False and use A_ee directly.")
            description.update(probability_min=float(weight.min()),probability_max=float(weight.max()),
                               crystal_symmetrization_allowed=bool(c4 and mirror and zmirror))
        elapsed=perf_counter()-start
        self._ee_patch_interaction_cache=(g,revision,weight,dict(description))
        return weight,description,elapsed

    def createAmatrix_Bindependent_ee_patches(
        self, temperature_K, strength, *, n_energy=11, energy_clustering=4.0,
        include_normal=True, include_umklapp=True, batch_size=256,
        thermal_tail_tolerance=1e-12, add_to_A=False, backend="auto", n_threads=None,
    ):
        """Build the same reduced-FS operator using cached geometry.

        All physical/numerical defaults match the original deterministic
        builder. ``auto`` uses optional Numba kernels (float64, no fastmath),
        otherwise NumPy/SciPy. ``numpy`` explicitly selects that fallback.
        Up to eight available CPU threads are used unless n_threads is given.
        Changing only strength can reuse the last completed operator.

        See iter_ee_patch_matrices for sharing kernels over a temperature sweep.
        The experimental local-band/hypersphere approximations are unchanged.
        """
        return next(self.iter_ee_patch_matrices(
            [temperature_K], strength, n_energy=n_energy, energy_clustering=energy_clustering,
            include_normal=include_normal, include_umklapp=include_umklapp, batch_size=batch_size,
            thermal_tail_tolerance=thermal_tail_tolerance, add_to_A=add_to_A,
            backend=backend, n_threads=n_threads))

    def _ee_patch_quadrature(self, n_energy, energy_clustering):
        """Cache the original quadrature, including its fourth-energy mask."""
        emax = self.ee_patch_settings["energy_halfwidth_eV"]
        key = (emax, int(n_energy), float(energy_clustering))
        cached = getattr(self, "_ee_patch_quadrature_cache", None)
        if cached is None or cached[0] != key:
            nodes, weights = np.polynomial.legendre.leggauss(n_energy)
            if energy_clustering > 0:
                x = energy_clustering*nodes
                energies = emax*np.sinh(x)/np.sinh(energy_clustering)
                weights = weights*emax*energy_clustering*np.cosh(x)/np.sinh(energy_clustering)
            else:
                energies = emax*nodes; weights = emax*weights
            e = np.array(np.meshgrid(energies,energies,energies,indexing="ij")).reshape(3,-1)
            quadrature = np.prod(np.array(np.meshgrid(weights,weights,weights,indexing="ij")),axis=0).ravel()
            fourth = e[0]+e[1]-e[2]
            valid = np.abs(fourth) <= emax
            cached = (key, e[:,valid], fourth[valid], quadrature[valid])
            self._ee_patch_quadrature_cache = cached
        return cached

    def _ee_patch_runtime(self):
        """Small reusable factors; never cache the collision-by-energy tensor."""
        from scipy.special import gamma
        g = self.ee_patch_geometry
        cached = getattr(self, "_ee_patch_runtime_cache", None)
        if cached is None or cached[0] is not g:
            inverse = 1/np.sqrt(g["normal2"])
            radius2 = (gamma(4)/np.pi**3)**(1/3)
            volume = np.pi**2.5/gamma(3.5)
            cached = (g, np.ascontiguousarray(g["coefficients"]*inverse[:,None]),
                      g["delta"]*inverse, volume*g["measure"]*inverse,
                      inverse, radius2, volume)
            self._ee_patch_runtime_cache = cached
        return cached

    @staticmethod
    def _ee_patch_call_compiled(function, threads, *args):
        # Restore the caller's thread setting before returning/yielding.
        previous = get_num_threads()
        try:
            set_num_threads(threads)
            return function(*args)
        finally:
            set_num_threads(previous)

    def _ee_patch_assemble(self, coefficient, compiled, threads, include_normal, include_umklapp):
        g, settings, q = self.ee_patch_geometry, self.ee_patch_settings, self.ee_affine_pinv
        # Bound private accumulators to ~64 MiB; large response meshes can
        # continue using SciPy instead of allocating a matrix per worker.
        per_block = 8*(2*self.n*self.n+8*self.n+32)
        blocks = min(8, (64*1024**2)//max(per_block,1))
        if compiled and blocks >= 1:
            local = g["local"]
            gram, cross, affine = self._ee_patch_call_compiled(
                _ee_patch_assemble_compiled, threads, local.indptr, local.indices, local.data,
                g["correction"], g["normal"], coefficient, self.n, blocks,
                include_normal, include_umklapp)
            gram, cross, affine = gram.sum(axis=0), cross.sum(axis=0), affine.sum(axis=0)
        matrices = {}
        for channel,(name,select,enabled) in enumerate((("normal",g["normal"],include_normal),
                                                       ("umklapp",~g["normal"],include_umklapp))):
            if enabled and np.any(coefficient):
                if compiled and blocks >= 1:
                    matrix = gram[channel]+gram[channel].T
                    diagonal = np.diag_indices(self.n)
                    matrix[diagonal] *= .5
                    mixed = cross[channel]@q
                    matrix += mixed+mixed.T+q.T@affine[channel]@q
                else:
                    local=g["local"][select]; correction=g["correction"][select]; w=coefficient[select]
                    weighted_local=local.multiply(np.sqrt(w)[:,None]).tocsr()
                    mixed=(local.T@(w[:,None]*correction))@q
                    matrix=(weighted_local.T@weighted_local).toarray()+mixed+mixed.T+q.T@(correction.T@(w[:,None]*correction))@q
                if settings["use_symmetry"]:
                    base=matrix.copy(); matrix=np.zeros_like(base)
                    nz,nphi=self.ee_shape
                    grid=np.arange(self.n).reshape(nz,nphi)
                    for rotation in range(4):
                        permutation=grid[:,(np.arange(nphi)+rotation*nphi//4)%nphi].ravel()
                        matrix += base[np.ix_(permutation,permutation)]
                matrix=.5*(matrix+matrix.T)
            else:
                matrix=np.zeros((self.n,self.n))
            matrices[name]=matrix/self.ee_state_weights[:,None]
        return matrices

    def iter_ee_patch_matrices(
        self, temperatures_K, strength, *, n_energy=11, energy_clustering=4.0,
        include_normal=True, include_umklapp=True, batch_size=256,
        thermal_tail_tolerance=1e-12, add_to_A=False, backend="auto", n_threads=None,
    ):
        """Yield/install matrices in input-T order, sharing each kernel evaluation.

        Before each yield, A_ee, its two channels, and ee_diagnostics are set
        for that temperature. Existing symmetrization and conductivity calls
        can therefore run inside the loop unchanged. Only a coefficient per
        collision and temperature is stored; kernel blocks are not retained.
        Each temperature keeps its ORIGINAL thermal-pruning mask. Summation
        order can differ from separate calls, at float64 roundoff level.

        Do not rebuild/mutate geometry or advance another ee iterator on this
        instance while consuming this iterator. Saved version-1 geometry files
        remain compatible; derived runtime caches are rebuilt on loading.
        """
        import os
        from time import perf_counter
        from scipy.special import expit
        start = perf_counter()
        if not hasattr(self,"ee_patch_geometry"):
            raise RuntimeError("Call create_ee_patch_mesh first.")
        temperatures = np.asarray(list(temperatures_K),dtype=float)
        if temperatures.ndim != 1 or len(temperatures) == 0 or np.any(~np.isfinite(temperatures)) or np.any(temperatures < 0):
            raise ValueError("Physical temperatures must be a nonempty sequence of finite nonnegative values.")
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("Strength must be finite and nonnegative.")
        if not isinstance(n_energy,(int,np.integer)) or n_energy < 3:
            raise ValueError("n_energy must be an integer >=3.")
        if not np.isfinite(energy_clustering) or energy_clustering < 0:
            raise ValueError("energy_clustering must be finite and nonnegative.")
        if not isinstance(batch_size,(int,np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not include_normal and not include_umklapp:
            raise ValueError("Select at least one collision channel.")
        if not np.isfinite(thermal_tail_tolerance) or not 0 <= thermal_tail_tolerance < 1:
            raise ValueError("thermal_tail_tolerance must lie in [0,1).")
        if backend not in ("auto","numpy","numba"):
            raise ValueError("backend must be 'auto', 'numpy', or 'numba'.")
        if n_threads is not None and (not isinstance(n_threads,(int,np.integer)) or n_threads < 1):
            raise ValueError("n_threads must be a positive integer.")
        compiled = backend != "numpy" and njit is not None
        if backend == "numba" and not compiled:
            raise ImportError("Install numba to select backend='numba', or use backend='numpy'.")
        if compiled:
            from numba import config
            available = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
            threads = min(8,available,get_num_threads()) if n_threads is None else int(n_threads)
            if threads > config.NUMBA_NUM_THREADS:
                raise ValueError("n_threads exceeds Numba's configured thread limit.")
        else:
            threads = 1
        g, settings = self.ee_patch_geometry, self.ee_patch_settings
        for current,previous in zip((self.stateslist,self.dedk_list,self.patcharealist),self._ee_patch_response_snapshot):
            if current.shape != previous.shape or not np.allclose(current,previous,rtol=0,atol=1e-12):
                raise ValueError("The response mesh changed; rebuild the collision geometry.")
        self.prepare_ee_mesh(settings["reciprocal_lattice"])
        key,e,fourth,quadrature = self._ee_patch_quadrature(n_energy,energy_clustering)
        weights, keeps, dropped = [],[],[]
        for temperature in temperatures:
            thermal=np.zeros(len(fourth))
            if temperature > 0 and strength > 0:
                kBT=8.617333262145e-5*temperature
                thermal=(strength/(4*kBT))*quadrature*expit(-e[0]/kBT)*expit(-e[1]/kBT)*expit(e[2]/kBT)*expit(fourth/kBT)
            order=np.argsort(thermal)
            cumulative=np.cumsum(thermal[order])
            keep=order[cumulative>thermal_tail_tolerance*thermal.sum()]
            dropped.append(float(max(thermal.sum()-thermal[keep].sum(),0)))
            weights.append(thermal[keep]); keeps.append(keep)
        # A single-T call preserves the original energy ordering exactly.
        union = keeps[0] if len(temperatures)==1 else np.unique(np.concatenate(keeps))
        thermal = np.zeros((len(union),len(temperatures)))
        for column,(keep,weight) in enumerate(zip(keeps,weights)):
            if len(temperatures)==1:
                thermal[:,column]=weight
            else:
                thermal[np.searchsorted(union,keep),column]=weight
        runtime = self._ee_patch_runtime()
        _,scaled,delta0,factor,inverse,radius2,volume = runtime
        interaction_revision=getattr(self,"_ee_interaction_revision",0)
        interaction_weight,interaction_description,interaction_seconds=self._ee_patch_interaction()
        if not np.isscalar(interaction_weight) or interaction_weight!=1.0:
            factor=factor*interaction_weight
        signature = (key,float(temperatures[0]),bool(include_normal),bool(include_umklapp),
                     float(thermal_tail_tolerance),keeps[0].tobytes(),compiled,threads,interaction_revision)
        cached=getattr(self,"_ee_patch_result_cache",None)
        cache_hit=(len(temperatures)==1 and strength>0 and cached is not None
                   and cached[0] is g and cached[1]==signature)
        integral_start=perf_counter()
        if cache_hit:
            coefficients=None
        elif not np.any(thermal) or interaction_description["probability_max"]==0:
            coefficients=np.zeros((len(delta0),len(temperatures)))
        elif compiled:
            coefficients=self._ee_patch_call_compiled(_ee_patch_integrate_compiled,threads,
                scaled,delta0,factor,np.ascontiguousarray(e[:,union]),np.ascontiguousarray(thermal),radius2)
        else:
            coefficients=np.zeros((len(delta0),len(temperatures)))
            selected=e[:,union]
            for begin in range(0,len(delta0),batch_size):
                end=min(begin+batch_size,len(delta0))
                delta=scaled[begin:end]@selected
                delta+=delta0[begin:end,None]
                np.square(delta,out=delta);delta*=-1;delta+=radius2
                np.maximum(delta,0,out=delta)
                kernel=np.sqrt(delta);kernel*=delta;kernel*=delta
                coefficients[begin:end]=factor[begin:end,None]*(kernel@thermal)
        integral_seconds=perf_counter()-integral_start
        bound_factor=volume*radius2**2.5*np.sum(g["measure"]*inverse*interaction_weight)
        for column,temperature in enumerate(temperatures):
            if self.ee_patch_geometry is not g:
                raise ValueError("Collision geometry changed while consuming a temperature iterator.")
            if getattr(self,"_ee_interaction_revision",0)!=interaction_revision:
                raise ValueError("Interaction changed while consuming a temperature iterator.")
            assembly_start=perf_counter()
            if cache_hit:
                ratio=strength/cached[2]
                matrices={"normal":cached[3]*ratio,"umklapp":cached[4]*ratio}
                energy_residual=cached[5]
            else:
                coefficient=np.ascontiguousarray(coefficients[:,column])
                matrices=self._ee_patch_assemble(coefficient,compiled,threads,include_normal,include_umklapp)
                total=float(coefficient.sum())
                energy_residual=float(np.sqrt(np.sum(coefficient*g['energy_error']**2)/total)) if total else 0.0
            self.A_ee_normal=matrices["normal"];self.A_ee_umklapp=matrices["umklapp"]
            self.A_ee=self.A_ee_normal+self.A_ee_umklapp
            assembly_seconds=perf_counter()-assembly_start
            self.ee_diagnostics={"method":"deterministic conditional hypersphere patches",
                "temperature_K":float(temperature),"strength_eV_per_ps":float(strength),
                "include_normal":bool(include_normal),"include_umklapp":bool(include_umklapp),
                "mesh":dict(settings),"n_energy":int(n_energy),"energy_clustering":float(energy_clustering),
                "retained_energy_triples":int(len(keeps[column])),
                "thermal_tail_tolerance":float(thermal_tail_tolerance),
                "discarded_coefficient_sum_bound":float(dropped[column]*bound_factor),
                "geometry_reused":True,"physical_reweight_seconds":perf_counter()-start,
                "representative_energy_residual_rms_eV":energy_residual,
                "backend":"numba" if compiled else "numpy","n_threads":threads,
                "coefficient_seconds":integral_seconds,"assembly_seconds":assembly_seconds,
                "temperature_batch_size":int(len(temperatures)),"operator_cache_hit":bool(cache_hit)}
            self.ee_diagnostics.update(interaction=dict(interaction_description),
                                       interaction_evaluation_seconds=interaction_seconds)
            self.ee_diagnostics.update(self.diagnose_ee_matrix())
            if len(temperatures)==1 and strength>0:
                self._ee_patch_result_cache=(g,signature,float(strength),self.A_ee_normal.copy(),
                                             self.A_ee_umklapp.copy(),energy_residual)
            if add_to_A:
                self.add_ee_to_A_Bindependent()
            yield self.A_ee
            start=perf_counter()

    def symmetrized_ee_matrix(self):
        """Return the full LSCO ee operator averaged over D4 and kz reflection.

        This is the same temperature-independent variance reduction as in the
        T^2 benchmark. It requires the combined normal+Umklapp operator and a
        tetragonal mesh with nphi divisible by four. Averaging is performed on
        M*A to preserve weighted symmetry and positivity. The raw A_ee and its
        separate normal/Umklapp components are left available for diagnostics.
        Install the returned matrix explicitly in A_Bindependent if desired.
        """
        if not hasattr(self, "A_ee"):
            raise RuntimeError("Build A_ee before averaging its crystal symmetries.")
        if not self.ee_diagnostics.get("interaction",{}).get("crystal_symmetrization_allowed",True):
            raise ValueError("Interaction does not have D4 and kz-reflection symmetry; use A_ee directly.")
        if not (self.ee_diagnostics["include_normal"] and self.ee_diagnostics["include_umklapp"]):
            raise ValueError("This helper requires the combined normal+Umklapp operator.")
        nz, nphi = self.ee_shape
        if nphi % 4:
            raise ValueError("The tetragonal symmetry average needs nphi divisible by four.")
        nodes = np.arange(self.n).reshape(nz, nphi)
        weighted = self.ee_state_weights[:, None]*self.A_ee
        averaged = np.zeros_like(weighted)
        for flip_z in (False, True):
            zindex = (-np.arange(nz)) % nz if flip_z else np.arange(nz)
            for flip_phi in (False, True):
                j = -np.arange(nphi) if flip_phi else np.arange(nphi)
                for rotation in range(4):
                    permutation = nodes[zindex[:, None], (j+rotation*nphi//4)[None, :] % nphi].ravel()
                    if not np.allclose(self.ee_radii[permutation], self.ee_radii, rtol=1e-6, atol=1e-10):
                        raise ValueError("The FS mesh does not have the required tetragonal symmetries.")
                    if not np.allclose(self.ee_state_weights[permutation], self.ee_state_weights,
                                       rtol=1e-5, atol=1e-12):
                        raise ValueError("The FS integration weights do not have the required symmetries.")
                    averaged += weighted[np.ix_(permutation, permutation)]/16
        return averaged/self.ee_state_weights[:, None]

    def diagnose_ee_matrix(self, check_eigenvalues=False):
        """Conservation and weighted-symmetry diagnostics; eigenvalues optional.

        These are algebraic checks, not estimates of integration accuracy.
        Effective sample counts and independent-seed/mesh/width convergence
        must also be assessed. Eigenvalues cost O(N^3).
        """
        if not hasattr(self, "A_ee"):
            raise RuntimeError("Build A_ee first.")
        weighted = self.ee_state_weights[:, None]*self.A_ee
        scale = max(float(np.linalg.norm(weighted)), np.finfo(float).tiny)
        normal_weighted = self.ee_state_weights[:, None]*self.A_ee_normal
        normal_scale = max(float(np.linalg.norm(normal_weighted)), np.finfo(float).tiny)
        result = {
            "weighted_symmetry_relative": float(np.linalg.norm(weighted-weighted.T)/scale),
            "particle_null_relative": float(np.linalg.norm(weighted @ np.ones(self.n))/(scale*np.sqrt(self.n))),
            "particle_left_null_relative": float(np.linalg.norm(np.sum(weighted, axis=0))/(scale*np.sqrt(self.n))),
            "normal_momentum_null_relative": [
                float(np.linalg.norm(normal_weighted @ p)/(normal_scale*np.linalg.norm(p)))
                for p in self.ee_affine_nodes[:, 1:].T
            ],
        }
        if check_eigenvalues:
            result["minimum_weighted_eigenvalue"] = float(np.linalg.eigvalsh(0.5*(weighted+weighted.T))[0])
        return result

    def add_ee_to_A_Bindependent(self, *, symmetrize=False, fix_constant=False):
        """Install A_ee once, replacing this method's previous ee contribution.

        Preserve the existing impurity and other B-independent operators.
        Repeated calls replace the previously installed ee term and optional
        gauge projector rather than accumulating either of them. symmetrize
        selects the existing crystal-averaged ee matrix, leaving raw A_ee intact.

        fix_constant adds the unit constant-mode projector only when the base
        operator still annihilates the constant mode. A nonzero isotropic
        gamma*I already lifts that mode and is retained without a projector.
        This projector fixes a gauge; it is not a physical residual rate.

        Reinitializing the isotropic matrix clears the installation record.
        Do not manually replace A_Bindependent between calls; initialize the
        non-ee base first and use this helper for subsequent ee replacements.
        """
        if not hasattr(self, "A_ee"):
            raise RuntimeError("Build A_ee before adding it.")
        addition = self.symmetrized_ee_matrix() if symmetrize else self.A_ee.copy()
        previous = getattr(self, "_ee_added_matrix", None)
        base = self.A_Bindependent if previous is None else self.A_Bindependent-previous
        gauge_fixed = False
        if fix_constant:
            ones = np.ones(self.n)
            scale = max(float(np.linalg.norm(base))*np.sqrt(self.n),np.finfo(float).tiny)
            if np.linalg.norm(base@ones) <= 1e-12*scale:
                weights = (self.ee_state_weights if hasattr(self,"ee_state_weights") else
                           self.patcharealist/np.linalg.norm(self.dedk_list,axis=1))
                addition += np.outer(ones,weights/np.sum(weights))
                gauge_fixed = True
        self.A_Bindependent[:] = base+addition
        self._ee_added_matrix = addition.copy()
        self.ee_constant_gauge_fixed = gauge_fixed

    def createAmatrix_Bdependent(self,B):
        #creates a sparse matrix self.A_Bdependent that is added to self.A_Bindependent to get the total self.A (total scattering-matrix)
        self.A_Bdependent = np.zeros((self.n,self.n))

        if np.linalg.norm(B) == 0:
            #no terms to be added if B=0
            return

        self.B = B
        crosslist  = np.cross(self.dedk_list,self.B) #crosslist[i]  = dedk(state[i]) x B
        dotlist_inplane = np.sum(crosslist*self.deltaparray_inplane_unitvectors,axis=1) #dotlist_inplane[i] = (dedk(state[i]) x B) . unitvec(state[i+1] - state[i-1])
        dotlist_outofplane = np.sum(crosslist*self.deltaparray_outofplane_unitvectors,axis=1) #dotlist_outofplane[i] = (dedk(state[i]) x B) . unitvec(state[i+1] - state[i-1]) for out of plane states
        graddatalist_inplane = dotlist_inplane/(self.deltaparray_inplane_norms*(6.582119569**2)) #graddatalist[i] = (dedk(state[i]) x B) . unitvec(state[i+1] - state[i-1])/norm(state[i+1] - state[i-1])
        graddatalist_outofplane = dotlist_outofplane/(self.deltaparray_outofplane_norms*(6.582119569**2)) #graddatalist[i] = (dedk(state[i]) x B) . unitvec(state[i+1] - state[i-1])/norm(state[i+1] - state[i-1]) for out of plane states

        i=0 #i corresponds to the ith orbit that is being iterated
        n = len(self.fermiSurfaceInstance.FSorbits) #n is the number of orbits
        for orbit in self.fermiSurfaceInstance.FSorbits:
            m = len(orbit) #m is the number of states on the current orbit

            stateindices = np.arange(m) #stateindex[i] corresponds to the ith state on orbit

            Amatrixpositions = self.Amatrixpositionlist[i,stateindices] #Amatrixpositions[i] corresponds to the index of stateindex[i] in the Amatrix

            #off diagonal terms that simulate the derivative term from the boltzmann equation, in plane
            next_Amatrixpositions_inplane = self.Amatrixpositionlist[i,(stateindices+1)%m] #next_Amatrixpositions_inplane[i] corresponds to index of the next in plane state to stateindex[i] in the Amatrix
            prev_Amatrixpositions_inplane = self.Amatrixpositionlist[i,(stateindices-1)%m] #prev_Amatrixpositions_inplane[i] corresponds to index of the previous in plane state to stateindex[i] in the Amatrix

            graddata_inplane = graddatalist_inplane[Amatrixpositions] #graddata_inplane[i] corresponds to the derivative term in plane for stateindex[i]

            self.A_Bdependent[Amatrixpositions,next_Amatrixpositions_inplane] += graddata_inplane
            self.A_Bdependent[Amatrixpositions,prev_Amatrixpositions_inplane] += -graddata_inplane

            #off diagonal terms that simulate the derivative term from the boltzmann equation, out of plane
            next_Amatrixpositions_outofplane = self.Amatrixpositionlist[(i+1)%n,stateindices]
            prev_Amatrixpositions_outofplane = self.Amatrixpositionlist[(i-1)%n,stateindices]

            graddata_outofplane = graddatalist_outofplane[Amatrixpositions]

            self.A_Bdependent[Amatrixpositions,next_Amatrixpositions_outofplane] += graddata_outofplane
            self.A_Bdependent[Amatrixpositions,prev_Amatrixpositions_outofplane] += -graddata_outofplane

            i += 1
