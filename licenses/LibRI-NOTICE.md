# LibRI contraction code

The 2D contraction kernels in `include/gdla/contractions/detail` and `src/atom_pair_gpu.cpp` are adapted from
the LibRI project's `loop3-2d-contractions` branch, including its December 1, 2026
atom-order update. The Gamma GPU kernels also incorporate the December 1, 2026
LibRI V100-tested pinned-panel, GW weighting, and polarizability changes. The upstream project is <https://github.com/abacusmodeling/LibRI>.
The kernels and their modifications are distributed under the GNU Lesser General
Public License, version 3. Copies of that license and the GNU General Public
License, version 3, accompany this notice.

LibGDLA places the kernels in its own namespace, calls the installed LibDDLA GPU
interface directly, and exposes the existing rank-local tensor-map interface to
GW, polarizability, and raw exact exchange. It depends on the public LibRI tensor
and BLAS headers. Original LibRI GW and RPA serve as independent references in
the consumer test.
