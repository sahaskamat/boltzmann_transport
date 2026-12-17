import numpy as np
import scipy as sp

from transport import scattering_kernels


def kronecker_delta(x, y, atol=1e-5):
    return np.isclose(x, y, atol=atol).astype(int)


class scatteringMatrix:
    def __init__(self, dispersionInstance, fermiSurfaceInstance):
        self.dispersionInstance = dispersionInstance
        self.fermiSurfaceInstance = fermiSurfaceInstance

    def createAmatrix_Bindependent_isotropic(self, invtau_iso, invtau_aniso=None, n = 12):
        orbits = self.fermiSurfaceInstance.FSorbits
        self.stateslist = orbits.reshape(-1, 3)
        self.n = len(self.stateslist)
        self.invtau_iso = invtau_iso
        self.invtau_iso_list = np.full(self.n, invtau_iso, dtype=float)
        self.angleslist = np.arctan2(self.stateslist[:, 1], self.stateslist[:, 0])

        if invtau_aniso is not None:
            self.invtau_aniso_list = (np.abs(np.cos(2*self.angleslist))**n) * invtau_aniso
        else:
            self.invtau_aniso_list = np.zeros(self.n, dtype=float)

        self.A_Bindependent = sp.sparse.diags(self.invtau_iso_list + self.invtau_aniso_list, format="csc")

        grid = np.arange(self.n).reshape(orbits.shape[:2])
        self.Amatrixpositionlist = grid
        self.field_rows = np.tile(grid.ravel(), 4)
        self.field_columns = np.concatenate([
            np.roll(grid, shift, axis=axis).ravel()
            for axis in (1, 0) for shift in (-1, 1)
        ])

        inplane = np.roll(orbits, -1, axis=1) - np.roll(orbits, 1, axis=1)
        outofplane = np.roll(orbits, -1, axis=0) - np.roll(orbits, 1, axis=0)
        bz_length = 2 * np.pi / self.fermiSurfaceInstance.c
        outofplane = (outofplane + bz_length / 2) % bz_length - bz_length / 2
        self.deltaparray_inplane = inplane.reshape(-1, 3)
        self.deltaparray_outofplane = outofplane.reshape(-1, 3)
        self.deltaparray_inplane_norms = np.linalg.norm(self.deltaparray_inplane, axis=1)
        self.deltaparray_outofplane_norms = np.linalg.norm(self.deltaparray_outofplane, axis=1)
        self.deltaparray_inplane_unitvectors = self.deltaparray_inplane / self.deltaparray_inplane_norms[:, None]
        self.deltaparray_outofplane_unitvectors = self.deltaparray_outofplane / self.deltaparray_outofplane_norms[:, None]

        self.mesh_basis = np.stack((self.deltaparray_inplane, self.deltaparray_outofplane), axis=-1)
        transposed_basis = self.mesh_basis.transpose(0, 2, 1)
        self.mesh_metric = transposed_basis @ self.mesh_basis
        self.dual_basis = np.linalg.solve(self.mesh_metric, transposed_basis)
        self.patcharealist = np.linalg.norm(np.cross(self.deltaparray_inplane, self.deltaparray_outofplane), axis=1) / 4
        self.inplanelengthlist = self.deltaparray_inplane_norms / 2
        self.dedk_list = np.transpose(self.dispersionInstance.dedk(self.stateslist.T))
        self.dgdt_out_list = np.zeros(self.n)
        self._rates = None

    def create_Hfunc(self, scatteringmodel, delta_in_k, **kwargs):
        self.delta_in_k = delta_in_k
        fs = self.fermiSurfaceInstance
        g = np.array([fs.g1, fs.g2, fs.g3])
        kernel = getattr(scattering_kernels, scatteringmodel)

        def H_func(k, kprime):
            q = k - kprime
            q = q - np.round(q / g) * g
            return np.nan_to_num(kernel(q, g, **kwargs), nan=0.0, posinf=0.0)

        self.H_func = H_func
        self._rates = None

    def _scattering_rates(self):
        if not self.delta_in_k:
            if sp.sparse.issparse(self.A_Bindependent):
                self.A_Bindependent = self.A_Bindependent.toarray()
            speed = np.linalg.norm(self.dedk_list, axis=1)
            rates = np.array([
                self.H_func(state, self.stateslist) * self.patcharealist / speed
                for state in self.stateslist
            ])
            return rates, rates.sum(axis=1)

        # Each kz slice contributes one block. Its row sums give scattering out.
        weights = self.inplanelengthlist / np.linalg.norm(self.dedk_list[:, :2], axis=1)
        blocks, out = [], []
        for indices in self.Amatrixpositionlist:
            states = self.stateslist[indices]
            n = len(states)
            kernel = self.H_func(np.repeat(states, n, axis=0), np.tile(states, (n, 1)))
            rates = np.broadcast_to(kernel, (n * n,)).reshape(n, n) * weights[indices]
            blocks.append(sp.sparse.csc_matrix(rates))
            out.append(rates.sum(axis=1))
        rates = sp.sparse.block_diag(blocks, format="csc")
        if not sp.sparse.issparse(self.A_Bindependent):
            rates = rates.toarray()
        return rates, np.concatenate(out)

    def createAmatrix_Bindependent_fwdscatter_out(self):
        self._rates, out = self._scattering_rates()
        if sp.sparse.issparse(self.A_Bindependent):
            self.A_Bindependent.setdiag(self.A_Bindependent.diagonal() + out)
        else:
            self.A_Bindependent.flat[::self.n + 1] += out
        self.dgdt_out_list += out

    def createAmatrix_Bindependent_fwdscatter_in(self):
        if self._rates is None:
            self._rates, _ = self._scattering_rates()
        self.A_Bindependent -= self._rates
        self._rates = None

    def field_matrix(self, B):
        """Assemble the four mesh-neighbor couplings for a magnetic field."""
        coefficients = np.einsum("nik,nk->ni", self.dual_basis, np.cross(self.dedk_list, B))
        u, v = (coefficients / 6.582119569**2).T
        magnetic = sp.sparse.csc_matrix(
            (np.concatenate((u, -u, v, -v)), (self.field_rows, self.field_columns)),
            shape=(self.n, self.n),
        )
        return magnetic if sp.sparse.issparse(self.A_Bindependent) else magnetic.toarray()

    def createAmatrix_Bdependent(self, B):
        self.B = B
        self.A_Bdependent = self.field_matrix(B)

    def matrix_at_field(self, B):
        return self.A_Bindependent + self.field_matrix(B)
