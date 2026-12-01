#pragma once

#include <gdla/matrix.hpp>

namespace gdla {

// Collective over the configured grid. All ranks supply identical metadata.
template<class T>
Matrix<T> multiply(char op_a, char op_b, T alpha, const Matrix<T>& a, const Matrix<T>& b);

template<class T>
void pgemm(char op_a, char op_b, T alpha, const Matrix<T>& a, const Matrix<T>& b,
           T beta, Matrix<T>& c);

// For general output the opposite scalar triangle is preserved.
template<class T>
void pgemmt(Uplo uplo, char op_a, char op_b, T alpha, const Matrix<T>& a,
            const Matrix<T>& b, T beta, Matrix<T>& c);

} // namespace gdla
