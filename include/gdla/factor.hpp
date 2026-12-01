#pragma once

#include <gdla/matrix.hpp>

namespace gdla {

// Return zero on success or a one-based failing pivot. A numerical failure
// preserves the input matrix.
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
