// 第 11 步：矩阵乘积、operation.hpp 与 BLAS Level 3
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/mublas.hpp>

#include <complex>
#include <limits>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;
using cd = std::complex<double>;

namespace {

// 确定性的伪随机数（线性同余），取值 [-1, 1)
struct lcg {
    unsigned long long s = 12345;
    double operator()() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return double(s >> 11) / double(1ULL << 53) * 2.0 - 1.0;
    }
};

template <class M>
M random_matrix(size_type m, size_type n, lcg& g) {
    M a(m, n);
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j) a(i, j) = g();
    return a;
}

// 与库无关的参考实现：朴素三重循环
template <class A, class B>
matrix<double> naive_prod(const A& a, const B& b) {
    matrix<double> c(a.size1(), b.size2(), 0.0);
    for (size_type i = 0; i < a.size1(); ++i)
        for (size_type j = 0; j < b.size2(); ++j) {
            double s = 0;
            for (size_type k = 0; k < a.size2(); ++k) s += double(a(i, k)) * double(b(k, j));
            c(i, j) = s;
        }
    return c;
}

}  // namespace

// ---- prod(A, B) 表达式 -------------------------------------------------------

TEST(prod_matrix_matrix_basic) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}};
    matrix<double> B{{1, 0}, {0, 1}, {1, 1}};
    matrix<double> C = prod(A, B);
    CHECK(mat_near(C, matrix<double>{{4, 5}, {10, 11}}));
    CHECK_EQ(prod(A, B)(1, 0), 10.0);  // 惰性：只算一个元素
    CHECK(mat_near(prod(trans(B), trans(A)), trans(C)));
    CHECK(mat_near(prec_prod(A, B), C));
    CHECK(mat_near(prod(A, B) + C, 2.0 * C));  // 可以继续组合
    matrix<double> bad(2, 2);
    CHECK_THROWS(prod(A, bad), bad_size);
}

TEST(prod_structured_skips_zeros) {
    const double inf = std::numeric_limits<double>::infinity();
    triangular_matrix<double, lower> L(matrix<double>{{1, 0}, {2, 3}});
    matrix<double> B{{1, 1}, {inf, 1}};  // 第 1 行只与 L(i,1) 相乘，L(0,1) 是结构零
    matrix<double> C = prod(L, B);
    CHECK_EQ(C(0, 0), 1.0);
    CHECK_EQ(C(0, 1), 1.0);
    CHECK(C(1, 0) == inf);
}

// ---- detail::gemm_blocked ------------------------------------------------------

TEST(gemm_blocked_edges) {
    lcg g;
    // 小块参数，使 m、n、k 都跨越多个块且有不足 MR/NR 的边角
    using small = detail::gemm_blocking<8, 5, 12>;
    auto A = random_matrix<matrix<double>>(23, 17, g);
    auto B = random_matrix<matrix<double, column_major>>(17, 29, g);
    matrix<double> C(23, 29, 0.0);
    detail::gemm_blocked<small>(C, 1.0, A, B);
    CHECK(mat_near(C, naive_prod(A, B)));

    // C += alpha A B（累加，不清零）
    detail::gemm_blocked<small>(C, -2.0, A, B);
    CHECK(mat_near(C, -1.0 * naive_prod(A, B)));

    // 默认分块参数，尺寸跨越 MC = 64
    auto A2 = random_matrix<matrix<double>>(130, 70, g);
    auto B2 = random_matrix<matrix<double>>(70, 9, g);
    matrix<double> C2(130, 9, 0.0);
    detail::gemm_blocked(C2, 1.0, trans(trans(A2)), B2);
    CHECK(mat_near(C2, naive_prod(A2, B2)));

    // 退化尺寸：k = 0
    matrix<double> E1(3, 0), E2(0, 4), C3(3, 4, 1.0);
    detail::gemm_blocked(C3, 1.0, E1, E2);
    CHECK(mat_near(C3, matrix<double>(3, 4, 1.0)));
}

TEST(gemm_complex) {
    matrix<cd> A{{cd(1, 1), cd(2, 0)}, {cd(0, -1), cd(3, 2)}};
    matrix<cd> B{{cd(0, 1), cd(1, 0)}, {cd(2, 2), cd(-1, 1)}};
    matrix<cd> C(2, 2, cd(0));
    detail::gemm_blocked(C, cd(1), A, B);
    matrix<cd> R = prod(A, B);
    CHECK(mat_near(C, R));
}

// ---- operation.hpp -----------------------------------------------------------

TEST(axpy_prod_forms) {
    matrix<double> A{{1, 2, 3}, {4, 5, 6}};
    vector<double> x{1, 0, -1}, y(2, 99.0);
    axpy_prod(A, x, y);  // init = true：先清零
    CHECK(vec_near(y, vector<double>{-2, -2}));
    axpy_prod(A, x, y, false);  // 累加
    CHECK(vec_near(y, vector<double>{-4, -4}));
    vector<double> z(3);
    axpy_prod(vector<double>{1, 1}, A, z);
    CHECK(vec_near(z, vector<double>{5, 7, 9}));

    matrix<double> B{{1, 0}, {0, 1}, {1, 1}};
    matrix<double> C(2, 2, 5.0);
    axpy_prod(A, B, C);
    CHECK(mat_near(C, matrix<double>{{4, 5}, {10, 11}}));
    opb_prod(A, B, C, false);
    CHECK(mat_near(C, matrix<double>{{8, 10}, {20, 22}}));

    // 写入视图
    matrix<double> big(3, 3, 0.0);
    opb_prod(A, B, subrange(big, 1, 3, 1, 3));
    CHECK(mat_near(subrange(big, 1, 3, 1, 3), matrix<double>{{4, 5}, {10, 11}}));
    CHECK_EQ(big(0, 0), 0.0);
}

TEST(block_prod_matches) {
    lcg g;
    auto A = random_matrix<matrix<double>>(37, 41, g);
    auto B = random_matrix<matrix<double>>(41, 19, g);
    auto C = block_prod<matrix<double>, 16>(A, B);
    CHECK(mat_near(C, naive_prod(A, B)));
    auto Cc = block_prod<matrix<double, column_major>>(A, B);
    CHECK(mat_near(Cc, naive_prod(A, B)));
}

// ---- blas_3 ------------------------------------------------------------------

TEST(blas3_gmm) {
    lcg g;
    auto A = random_matrix<matrix<double>>(5, 4, g);
    auto B = random_matrix<matrix<double>>(4, 6, g);
    matrix<double> C(5, 6, std::numeric_limits<double>::quiet_NaN());
    blas_3::gmm(C, 0.0, 2.0, A, B);  // beta = 0：不读 C 的旧值（NaN 不传播）
    CHECK(mat_near(C, 2.0 * naive_prod(A, B)));
    matrix<double> C0(C);
    blas_3::gmm(C, 0.5, 1.0, A, B);
    CHECK(mat_near(C, 0.5 * C0 + naive_prod(A, B)));

    // 别名：A = A·A
    matrix<double> S{{1, 2}, {3, 4}};
    blas_3::gmm(S, 0.0, 1.0, S, S);
    CHECK(mat_near(S, matrix<double>{{7, 10}, {15, 22}}));

    // 转置操作数（TRANSA = 'T'）
    matrix<double> D(4, 4);
    blas_3::gmm(D, 0.0, 1.0, trans(A), A);
    CHECK(mat_near(D, naive_prod(trans(A), A)));
}

TEST(blas3_smm_hmm_tmm) {
    lcg g;
    auto X = random_matrix<matrix<double>>(4, 4, g);
    symmetric_matrix<double, lower> S(X);
    auto B = random_matrix<matrix<double>>(4, 3, g);
    matrix<double> C(4, 3);
    blas_3::smm(C, 0.0, 1.0, S, B);
    CHECK(mat_near(C, naive_prod(matrix<double>(S), B)));

    matrix<cd> HD{{cd(2, 0), cd(1, -1)}, {cd(1, 1), cd(3, 0)}};
    hermitian_matrix<cd, upper> H(HD);
    matrix<cd> Bc{{cd(1, 0), cd(0, 1)}, {cd(2, -1), cd(1, 1)}};
    matrix<cd> Cc(2, 2);
    blas_3::hmm(Cc, cd(0), cd(1), H, Bc);
    matrix<cd> R = prod(HD, Bc);
    CHECK(mat_near(Cc, R));

    triangular_matrix<double, upper> U(X);
    blas_3::tmm(C, 3.0, U, B);
    CHECK(mat_near(C, 3.0 * naive_prod(U, B)));
}

TEST(blas3_rank_k) {
    lcg g;
    auto A = random_matrix<matrix<double>>(4, 3, g);
    auto B = random_matrix<matrix<double>>(4, 3, g);
    symmetric_matrix<double, upper> S(4);
    blas_3::srk(S, 0.0, 1.0, A);
    CHECK(mat_near(S, naive_prod(A, trans(A))));
    blas_3::sr2k(S, 1.0, 0.5, A, B);
    CHECK(mat_near(S, naive_prod(A, trans(A)) + 0.5 * (naive_prod(A, trans(B)) + naive_prod(B, trans(A)))));

    matrix<cd> Ac{{cd(1, 2), cd(0, 1)}, {cd(3, -1), cd(2, 2)}, {cd(0.5, 0), cd(-1, 1)}};
    matrix<cd> Bc{{cd(0, 1), cd(1, 1)}, {cd(2, 0), cd(-1, 0)}, {cd(1, -1), cd(0, 2)}};
    hermitian_matrix<cd, lower> H(3);
    blas_3::hrk(H, 0.0, 1.0, Ac);  // 对角线须为实数
    matrix<cd> E = prod(Ac, herm(Ac));
    CHECK(mat_near(H, E));
    const cd alpha(0.3, 0.7);
    blas_3::hr2k(H, 2.0, alpha, Ac, Bc);
    matrix<cd> E2 = 2.0 * E + alpha * matrix<cd>(prod(Ac, herm(Bc))) + std::conj(alpha) * matrix<cd>(prod(Bc, herm(Ac)));
    CHECK(mat_near(H, E2));
    for (size_type i = 0; i < 3; ++i) CHECK_EQ(cd(H(i, i)).imag(), 0.0);
}

TEST(blas3_tsm_blocked) {
    lcg g;
    const size_type n = 150;  // > NB = 64：跨越多个对角块
    auto A = random_matrix<matrix<double>>(n, n, g);
    for (size_type i = 0; i < n; ++i) A(i, i) = double(n);  // 对角占优，保证良态
    auto X0 = random_matrix<matrix<double>>(n, 7, g);

    triangular_adaptor<matrix<double>, lower> L(A);
    matrix<double> B = naive_prod(L, X0);
    blas_3::tsm(B, 1.0, A, lower());
    CHECK(mat_near(B, X0, 1e-10));

    triangular_adaptor<matrix<double>, upper> U(A);
    B = 2.0 * naive_prod(U, X0);
    blas_3::tsm(B, 0.5, A, upper());
    CHECK(mat_near(B, X0, 1e-10));

    // 单位三角没有对角占优可用：随机单位下三角矩阵的条件数随 n 指数增长，所以把非对角元缩小
    matrix<double> As = (1.0 / double(n)) * A;
    triangular_adaptor<matrix<double>, unit_lower> UL(As);
    B = naive_prod(UL, X0);
    blas_3::tsm(B, 1.0, As, unit_lower());
    CHECK(mat_near(B, X0, 1e-10));

    // 转置操作数：Aᵀ 的上三角 = A 的下三角
    B = naive_prod(trans(L), X0);
    blas_3::tsm(B, 1.0, trans(A), upper());
    CHECK(mat_near(B, X0, 1e-10));

    // 结构化操作数 + 列主序目标
    triangular_matrix<double, lower> Lp(A);
    matrix<double, column_major> Bc = naive_prod(Lp, X0);
    blas_3::tsm(Bc, 1.0, Lp, lower());
    CHECK(mat_near(Bc, X0, 1e-10));
}
