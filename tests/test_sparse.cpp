// 第 12 步：稀疏向量 / 稀疏矩阵
#include "test_framework.hpp"
#include "test_util.hpp"

#include <mublas/mublas.hpp>

#include <complex>
#include <vector>

using namespace mublas;
using mtest::mat_near;
using mtest::vec_near;

namespace {

// 简单的线性同余随机数，保证测试可复现
struct lcg {
    unsigned long long s = 12345;
    double next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return double((s >> 33) % 2000) / 1000.0 - 1.0;
    }
    size_type below(size_type n) { return size_type((next() + 1.0) * 0.5 * double(n)) % n; }
};

// 约 density 比例的元素非零
matrix<double> random_sparse_dense(size_type m, size_type n, double density, lcg& g) {
    matrix<double> a(m, n, 0.0);
    for (size_type i = 0; i < m; ++i)
        for (size_type j = 0; j < n; ++j)
            if ((g.next() + 1.0) * 0.5 < density) a(i, j) = g.next();
    return a;
}

template <class V>
std::vector<size_type> stored_indices(const V& v) {
    std::vector<size_type> r;
    for (auto it = v.begin(); it != v.end(); ++it) r.push_back(it.index());
    return r;
}

}  // namespace

// ---- 稀疏向量 ---------------------------------------------------------------

template <class V>
void check_sparse_vector_basics() {
    V v(10);
    CHECK_EQ(v.nnz(), size_type(0));
    v(3) = 2.0;
    v(7) = -1.0;
    v(5) = 0.0;  // 写入零且不存在：不插入
    CHECK_EQ(v.nnz(), size_type(2));
    CHECK_EQ(double(v(4)), 0.0);  // 读取不插入
    const V& cv = v;
    CHECK_EQ(cv(3), 2.0);
    CHECK_EQ(v.nnz(), size_type(2));
    v(3) += 1.0;
    CHECK_EQ(cv(3), 3.0);
    CHECK((stored_indices(v) == std::vector<size_type>{3, 7}));
    CHECK_THROWS(v.insert_element(3, 1.0), external_logic);
    v.insert_element(0, 4.0);
    CHECK((stored_indices(v) == std::vector<size_type>{0, 3, 7}));
    v.erase_element(3);
    CHECK_EQ(v.nnz(), size_type(2));
    CHECK_EQ(cv(3), 0.0);
    CHECK_THROWS(v(10) = 1.0, bad_index);

    v *= 2.0;  // 只作用于已存储元素
    CHECK_EQ(cv(0), 8.0);
    CHECK_EQ(cv(7), -2.0);
    CHECK_EQ(v.nnz(), size_type(2));

    v.resize(5);  // 保留下标 < 5 的元素
    CHECK_EQ(v.size(), size_type(5));
    CHECK_EQ(v.nnz(), size_type(1));
    v.clear();
    CHECK_EQ(v.nnz(), size_type(0));
}

TEST(mapped_vector_basics) { check_sparse_vector_basics<mapped_vector<double>>(); }
TEST(compressed_vector_basics) { check_sparse_vector_basics<compressed_vector<double>>(); }

TEST(sparse_vector_assign_from_dense_skips_zeros) {
    vector<double> d{0, 1, 0, 0, 2, 0};
    compressed_vector<double> c(d);
    CHECK_EQ(c.nnz(), size_type(2));
    CHECK((c.index_data() == std::vector<size_type>{1, 4}));
    CHECK((c.value_data() == std::vector<double>{1, 2}));
    mapped_vector<double> m;
    m = d * 3.0;
    CHECK_EQ(m.size(), size_type(6));
    CHECK_EQ(m.nnz(), size_type(2));
    vector<double> back = m;  // 稠密 = 稀疏
    CHECK(vec_near(back, vector<double>{0, 3, 0, 0, 6, 0}));
}

TEST(sparse_vector_merge_iterator) {
    compressed_vector<double> a(8), b(8);
    a(1) = 2;
    a(4) = 5;
    b(4) = 1;
    b(7) = 3;
    auto e = a + b;
    static_assert(is_sparse_v<decltype(e)::storage_category>);
    std::vector<size_type> idx;
    std::vector<double> val;
    for (auto it = e.begin(); it != e.end(); ++it) {
        idx.push_back(it.index());
        val.push_back(*it);
    }
    CHECK((idx == std::vector<size_type>{1, 4, 7}));
    CHECK((val == std::vector<double>{2, 6, 3}));

    mapped_vector<double> d = a - b;
    CHECK_EQ(d.nnz(), size_type(3));
    CHECK(vec_near(d, vector<double>{0, 2, 0, 0, 4, 0, 0, -3}));

    // 稀疏 + 稠密 -> 稠密表达式
    vector<double> ones(8, 1.0);
    static_assert(is_dense_v<decltype(a + ones)::storage_category>);
    vector<double> r = a + ones;
    CHECK_EQ(r(4), 6.0);
    CHECK_EQ(r(0), 1.0);

    // 稠密 += 稀疏：只触碰非零元
    vector<double> acc(8, 0.0);
    noalias(acc) += a - b;
    CHECK(vec_near(acc, d));
}

TEST(sparse_vector_compound_assign_and_alias) {
    compressed_vector<double> a(6);
    a(2) = 1;
    a(5) = 2;
    mapped_vector<double> b(6);
    b(0) = 7;
    b(2) = -1;
    a += b;  // a(2) 变为 0：保留为显式零
    CHECK(vec_near(a, vector<double>{7, 0, 0, 0, 0, 2}));
    CHECK_EQ(a.nnz(), size_type(3));
    a += a;  // 别名安全
    CHECK(vec_near(a, vector<double>{14, 0, 0, 0, 0, 4}));
    a = a * 0.5 - b;  // 重新赋值会丢掉零
    CHECK(vec_near(a, vector<double>{0, 0, 1, 0, 0, 2}));
    CHECK_EQ(a.nnz(), size_type(2));
    a /= 2.0;
    CHECK_EQ(double(a(5)), 1.0);
}

TEST(sparse_vector_reductions) {
    mapped_vector<double> a(100);
    a(10) = 3;
    a(50) = -4;
    compressed_vector<double> b(100);
    b(50) = 2;
    b(99) = 1;
    CHECK_EQ(norm_1(a), 7.0);
    CHECK_NEAR(norm_2(a), 5.0, 1e-14);
    CHECK_EQ(norm_inf(a), 4.0);
    CHECK_EQ(index_norm_inf(a), size_type(50));
    CHECK_EQ(sum(a), -1.0);
    CHECK_EQ(inner_prod(a, b), -8.0);
    vector<double> d(100, 1.0);
    CHECK_EQ(inner_prod(d, a), -1.0);
    CHECK_EQ(a.nnz(), size_type(2));  // 规约不会插入元素
}

TEST(compressed_vector_push_back) {
    compressed_vector<double> v(5, 3);
    CHECK(v.nnz_capacity() >= size_type(3));
    v.push_back(0, 1);
    v.push_back(3, 2);
    CHECK_THROWS(v.push_back(3, 5), external_logic);
    CHECK_THROWS(v.push_back(5, 5), bad_index);
    CHECK(vec_near(v, vector<double>{1, 0, 0, 2, 0}));
}

TEST(sparse_vector_complex) {
    using cd = std::complex<double>;
    compressed_vector<cd> v(4);
    v(1) = cd(1, 2);
    compressed_vector<cd> w = conj(v);
    CHECK(w(1) == cd(1, -2));
    CHECK_EQ(w.nnz(), size_type(1));
}

// ---- 稀疏矩阵 ---------------------------------------------------------------

template <class M>
void check_sparse_matrix_basics() {
    M a(3, 4);
    CHECK_EQ(a.nnz(), size_type(0));
    a(0, 1) = 2.0;
    a(2, 3) = 5.0;
    a(1, 1) = 0.0;  // 不插入
    CHECK_EQ(a.nnz(), size_type(2));
    CHECK_EQ(double(a(1, 2)), 0.0);  // 读取不插入
    CHECK_EQ(a.nnz(), size_type(2));
    a(0, 1) *= 3.0;
    const M& ca = a;
    CHECK_EQ(ca(0, 1), 6.0);
    CHECK_THROWS(a.insert_element(2, 3, 1.0), external_logic);
    a.insert_element(1, 0, -1.0);
    CHECK(mat_near(a, matrix<double>{{0, 6, 0, 0}, {-1, 0, 0, 0}, {0, 0, 0, 5}}));
    a.erase_element(0, 1);
    CHECK_EQ(a.nnz(), size_type(2));
    CHECK_THROWS(a(3, 0) = 1.0, bad_index);

    // 访问者只回调已存储元素
    std::vector<size_type> cols;
    a.visit_row(2, [&](size_type j, double) { cols.push_back(j); });
    CHECK((cols == std::vector<size_type>{3}));
    std::vector<size_type> rows;
    a.visit_col(0, [&](size_type i, double) { rows.push_back(i); });
    CHECK((rows == std::vector<size_type>{1}));

    a *= 2.0;
    CHECK(mat_near(a, matrix<double>{{0, 0, 0, 0}, {-2, 0, 0, 0}, {0, 0, 0, 10}}));
    a.resize(2, 4);  // 丢掉第 2 行
    CHECK_EQ(a.nnz(), size_type(1));
    a.resize(3, 3);
    CHECK(mat_near(a, matrix<double>{{0, 0, 0}, {-2, 0, 0}, {0, 0, 0}}));
    a.resize(3, 3, false);
    CHECK_EQ(a.nnz(), size_type(0));
}

TEST(mapped_matrix_basics) {
    check_sparse_matrix_basics<mapped_matrix<double>>();
    check_sparse_matrix_basics<mapped_matrix<double, column_major>>();
}
TEST(compressed_matrix_basics) {
    check_sparse_matrix_basics<compressed_matrix<double>>();
    check_sparse_matrix_basics<compressed_matrix<double, column_major>>();
}
TEST(coordinate_matrix_basics) {
    check_sparse_matrix_basics<coordinate_matrix<double>>();
    check_sparse_matrix_basics<coordinate_matrix<double, column_major>>();
}

TEST(compressed_matrix_csr_csc_layout) {
    matrix<double> d{{1, 0, 2}, {0, 0, 3}, {4, 0, 0}};
    compressed_matrix<double> csr(d);
    CHECK((csr.index1_data() == std::vector<size_type>{0, 2, 3, 4}));
    CHECK((csr.index2_data() == std::vector<size_type>{0, 2, 2, 0}));
    CHECK((csr.value_data() == std::vector<double>{1, 2, 3, 4}));

    compressed_matrix<double, column_major> csc(d);
    CHECK((csc.index1_data() == std::vector<size_type>{0, 2, 2, 4}));
    CHECK((csc.index2_data() == std::vector<size_type>{0, 2, 0, 1}));
    CHECK((csc.value_data() == std::vector<double>{1, 4, 2, 3}));

    // 中间插入会更新后续的段起点
    csr(1, 0) = 9;
    CHECK((csr.index1_data() == std::vector<size_type>{0, 2, 4, 5}));
    CHECK(mat_near(csr, matrix<double>{{1, 0, 2}, {9, 0, 3}, {4, 0, 0}}));
}

TEST(coordinate_matrix_duplicates_and_lazy_sort) {
    coordinate_matrix<double> k(3, 3);
    k.append_element(0, 0, 1);
    k.append_element(1, 1, 2);
    CHECK(k.sorted());
    k.append_element(0, 0, 3);  // 重复 + 乱序
    k.append_element(2, 1, 4);
    k.append_element(1, 1, -2);  // 合并后为 0：仍保留
    CHECK(!k.sorted());
    CHECK_EQ(k.nnz(), size_type(3));  // nnz 触发排序合并
    CHECK(k.sorted());
    CHECK(mat_near(k, matrix<double>{{4, 0, 0}, {0, 0, 0}, {0, 4, 0}}));
    CHECK_THROWS(k.append_element(3, 0, 1), bad_index);

    // COO 组装 -> CSR 计算
    compressed_matrix<double> a(k);
    CHECK_EQ(a.nnz(), size_type(2));  // 转换时丢掉显式零
    CHECK((a.index1_data() == std::vector<size_type>{0, 1, 1, 2}));
}

TEST(sparse_matrix_expressions) {
    lcg g;
    matrix<double> da = random_sparse_dense(7, 5, 0.3, g);
    matrix<double> db = random_sparse_dense(7, 5, 0.3, g);
    compressed_matrix<double> a(da);
    mapped_matrix<double, column_major> b(db);

    // 稀疏 ± 稀疏：访问者归并
    compressed_matrix<double> s = a + b;
    CHECK(mat_near(s, matrix<double>(da + db)));
    coordinate_matrix<double> t = 2.0 * a - trans(trans(b));
    CHECK(mat_near(t, matrix<double>(2.0 * da - db)));

    // 稠密 = 稀疏表达式
    matrix<double> dd = a - b;
    CHECK(mat_near(dd, matrix<double>(da - db)));
    noalias(dd) += a;
    CHECK(mat_near(dd, matrix<double>(2.0 * da - db)));

    // 稀疏 += / -= 以及别名
    s += b;
    CHECK(mat_near(s, matrix<double>(da + 2.0 * db)));
    s -= s;
    CHECK(mat_near(s, matrix<double>(7, 5, 0.0)));

    // 稀疏 = 转置
    compressed_matrix<double> at = trans(a);
    CHECK(mat_near(at, matrix<double>(trans(da))));

    // 从结构化矩阵构造：只收集结构非零元
    matrix<double> sq{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    triangular_matrix<double, upper> u(sq);
    mapped_matrix<double> mu(u);
    CHECK_EQ(mu.nnz(), size_type(6));
    CHECK(mat_near(mu, u));
}

template <class SM>
void check_sparse_products() {
    lcg g;
    const size_type m = 20, n = 15, p = 9;
    matrix<double> da = random_sparse_dense(m, n, 0.2, g);
    matrix<double> db = random_sparse_dense(n, p, 0.3, g);
    vector<double> x(n), z(m);
    for (size_type i = 0; i < n; ++i) x(i) = g.next();
    for (size_type i = 0; i < m; ++i) z(i) = g.next();
    SM a(da);

    // 矩阵-向量
    vector<double> y1 = prod(a, x);
    CHECK(vec_near(y1, vector<double>(prod(da, x))));
    vector<double> y2 = prod(z, a);
    CHECK(vec_near(y2, vector<double>(prod(z, da))));
    vector<double> y3(m);
    axpy_prod(a, x, y3);
    CHECK(vec_near(y3, y1));
    vector<double> y4(n);
    axpy_prod(z, a, y4);
    CHECK(vec_near(y4, y2));

    // 稀疏 × 稀疏向量
    compressed_vector<double> sx(x);
    vector<double> y5 = prod(a, sx);
    CHECK(vec_near(y5, y1));

    // 矩阵-矩阵
    SM b(db);
    matrix<double> ref = prod(da, db);
    matrix<double> c1 = prod(a, b);
    CHECK(mat_near(c1, ref));
    matrix<double> c2(m, p);
    axpy_prod(a, b, c2);
    CHECK(mat_near(c2, ref));
    compressed_matrix<double> c3 = prod(a, db);  // 结果存入稀疏矩阵
    CHECK(mat_near(c3, ref));

    // BLAS 例程对稀疏输入同样适用
    vector<double> y6(m, 1.0);
    blas_2::gmv(y6, 2.0, 0.5, a, x);
    CHECK(vec_near(y6, vector<double>(2.0 * vector<double>(m, 1.0) + 0.5 * prod(da, x))));
    matrix<double> c4(m, p, 0.0);
    blas_3::gmm(c4, 0.0, 1.0, a, b);
    CHECK(mat_near(c4, ref));
}

TEST(sparse_products_all_types) {
    check_sparse_products<mapped_matrix<double>>();
    check_sparse_products<mapped_matrix<double, column_major>>();
    check_sparse_products<compressed_matrix<double>>();
    check_sparse_products<compressed_matrix<double, column_major>>();
    check_sparse_products<coordinate_matrix<double>>();
    check_sparse_products<coordinate_matrix<double, column_major>>();
}

TEST(sparse_matrix_norms_and_proxies) {
    compressed_matrix<double> a(3, 3);
    a(0, 0) = 1;
    a(1, 2) = -4;
    a(2, 1) = 2;
    CHECK_EQ(norm_1(a), 4.0);
    CHECK_EQ(norm_inf(a), 4.0);
    CHECK_NEAR(norm_frobenius(a), std::sqrt(21.0), 1e-14);
    CHECK_EQ(a.nnz(), size_type(3));

    // 代理写穿到稀疏矩阵
    row(a, 0)(2) = 7;
    CHECK_EQ(a.nnz(), size_type(4));
    CHECK_EQ(a(0, 2), 7.0);
    vector<double> r1 = row(a, 1);
    CHECK(vec_near(r1, vector<double>{0, 0, -4}));
    CHECK_EQ(a.nnz(), size_type(4));  // 读取行代理不插入
}
