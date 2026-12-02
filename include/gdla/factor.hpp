#pragma once

#include <gdla/matrix.hpp>

namespace gdla {

// Return zero on success or a one-based failing pivot. A numerical failure
// preserves the input matrix. A result is written into the matrix's existing
// storage: the dense buffer and existing sparse tiles keep their addresses,
// and fill-in tiles are added.
//
// Diagonal blocks must be square; there is no reblocking. Dense storage needs
// equal row and column block sizes. Tiled and atom-pair storage need row and
// column cuts that agree up to the last pivot, e.g. the same atom partition on
// both axes. potrs also needs B's rows cut like the factor's (for Dense with
// the same block size). Other layouts throw std::invalid_argument unchanged.
//
// General storage does not record which triangle holds a Cholesky factor.
// As in LAPACK, pass potrs the uplo used for potrf. Hermitian and Triangular
// storage record their triangle, and a mismatched uplo throws.
template<class T>
int potrf(Uplo uplo, Matrix<T>& a);

template<class T>
int pgetrf_nopiv(Matrix<T>& a);

template<class T>
int potrs(Uplo uplo, const Matrix<T>& a, Matrix<T>& b);

template<class T>
int potrf(char uplo, Matrix<T>& a);

template<class T>
int potrs(char uplo, const Matrix<T>& a, Matrix<T>& b);

} // namespace gdla
