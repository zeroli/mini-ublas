// detail/gemm_kernel.hpp —— 矩阵乘法 C += alpha·A·B 的两种内核
//
// 一、gemm_blocked：GotoBLAS / BLIS 式的分块 + 打包（pack）算法，用于稠密矩阵
//
//   for jc = 0..n  步长 NC                      ┐ B 的 KC×NC 块打包进 bp（L3 缓存大小）
//     for pc = 0..k  步长 KC                    ┘
//       pack B[pc:pc+kc, jc:jc+nc] -> bp
//       for ic = 0..m  步长 MC                  ┐ A 的 MC×KC 块打包进 ap（L2 缓存大小）
//         pack A[ic:ic+mc, pc:pc+kc] -> ap      ┘
//         for jr = 0..nc 步长 NR                ┐ 宏内核：遍历 MR×NR 的 C 小块
//           for ir = 0..mc 步长 MR              ┘
//             micro_kernel: C[ir:ir+MR, jr:jr+NR] += ap 横条 × bp 竖条    （寄存器中累加）
//
//   打包的意义：
//     * 把 A、B 的子块复制到连续缓冲区，之后的内层循环都是**步长为 1** 的顺序访问，
//       与 A、B 原来的布局（行主序/列主序/转置/视图/结构化矩阵）无关；
//     * A 的 MC×KC 块在 n/NR 次微内核调用中被重复使用，一直留在缓存里；
//     * 边角不足 MR / NR 的部分补 0，微内核永远处理完整的 MR×NR 块，没有分支。
//   打包时通过 a(i, j) 读取元素，所以 A、B 可以是任意矩阵表达式。
//
// 二、gemm_visit：基于访问者的"行 axpy"形式，用于稀疏/结构化矩阵
//     C(i, :) += A(i, k) · B(k, :)      对 A 第 i 行的每个结构非零元 A(i, k)
//   只触及 A、B 的结构非零元，代价与非零元个数成正比。
//
// 真正的高性能库（OpenBLAS、BLIS、MKL）的微内核是手写汇编/SIMD 内建函数，
// 这里用普通 C++ 循环表达同样的结构，编译器在 -O2 下通常能对它做一定的向量化。
#pragma once

#include "../matrix.hpp"

#include <algorithm>
#include <vector>

namespace mublas {
namespace detail {

constexpr size_type round_up(size_type x, size_type m) { return (x + m - 1) / m * m; }

// 分块参数。MC、NC 必须分别是 MR、NR 的倍数
template <size_type MC_, size_type KC_, size_type NC_, size_type MR_ = 4, size_type NR_ = 4>
struct gemm_blocking {
    static constexpr size_type MR = MR_, NR = NR_;
    static constexpr size_type MC = MC_, KC = KC_, NC = NC_;
    static_assert(MC % MR == 0 && NC % NR == 0, "MC/NC must be multiples of MR/NR");
    static_assert(KC > 0, "KC must be positive");
};
// 对 double：ap = 64×256×8B = 128KB（L2），bp = 256×512×8B = 1MB（L3）
using default_gemm_blocking = gemm_blocking<64, 256, 512>;
// block_prod<M, BS> 使用的"方块"参数
template <size_type BS>
using square_gemm_blocking = gemm_blocking<round_up(BS, 4), BS, round_up(BS, 4)>;

// A 的行块 [ic, ic+mc) × 列块 [pc, pc+kc) 切成高 MR 的横条；
// 每条横条内按 p（k 方向）为主序存放：buf[p*MR + i]
template <class Blk, class T, class E>
void pack_a(const E& a, size_type ic, size_type mc, size_type pc, size_type kc, T* buf) {
    constexpr size_type MR = Blk::MR;
    for (size_type ir = 0; ir < mc; ir += MR) {
        const size_type mr = std::min(MR, mc - ir);
        for (size_type p = 0; p < kc; ++p)
            for (size_type i = 0; i < MR; ++i) *buf++ = i < mr ? T(a(ic + ir + i, pc + p)) : T();
    }
}

// B 的行块 [pc, pc+kc) × 列块 [jc, jc+nc) 切成宽 NR 的竖条；每条内 buf[p*NR + j]
template <class Blk, class T, class E>
void pack_b(const E& b, size_type pc, size_type kc, size_type jc, size_type nc, T* buf) {
    constexpr size_type NR = Blk::NR;
    for (size_type jr = 0; jr < nc; jr += NR) {
        const size_type nr = std::min(NR, nc - jr);
        for (size_type p = 0; p < kc; ++p)
            for (size_type j = 0; j < NR; ++j) *buf++ = j < nr ? T(b(pc + p, jc + jr + j)) : T();
    }
}

// 微内核：acc[MR][NR] += Σ_p a(:, p) · b(p, :)ᵀ —— kc 次秩 1 更新，全部在寄存器/L1 中完成
template <class Blk, class T>
void micro_kernel(size_type kc, const T* a, const T* b, T (&acc)[Blk::MR][Blk::NR]) {
    for (size_type p = 0; p < kc; ++p, a += Blk::MR, b += Blk::NR)
        for (size_type i = 0; i < Blk::MR; ++i) {
            const T ai = a[i];
            for (size_type j = 0; j < Blk::NR; ++j) acc[i][j] += ai * b[j];
        }
}

// C += alpha · A · B（C 可以是任何支持 c(i, j) += v 的可写矩阵，包括视图）
template <class Blk = default_gemm_blocking, class C, class S, class E1, class E2>
void gemm_blocked(C& c, const S& alpha, const matrix_expression<E1>& ae, const matrix_expression<E2>& be) {
    using T = promote_t<typename E1::value_type, typename E2::value_type>;
    constexpr size_type MR = Blk::MR, NR = Blk::NR;
    const E1& a = ae();
    const E2& b = be();
    const size_type m = a.size1(), k = a.size2(), n = b.size2();
    MUBLAS_CHECK_SIZE(k, b.size1());
    MUBLAS_CHECK_SIZE(c.size1(), m);
    MUBLAS_CHECK_SIZE(c.size2(), n);

    // 缓冲区按实际问题规模裁剪：小矩阵 / LU 的窄面板更新不必每次分配并清零 1MB
    std::vector<T> ap(round_up(std::min(Blk::MC, m), MR) * std::min(Blk::KC, k));
    std::vector<T> bp(std::min(Blk::KC, k) * round_up(std::min(Blk::NC, n), NR));
    for (size_type jc = 0; jc < n; jc += Blk::NC) {
        const size_type nc = std::min(Blk::NC, n - jc);
        for (size_type pc = 0; pc < k; pc += Blk::KC) {
            const size_type kc = std::min(Blk::KC, k - pc);
            pack_b<Blk>(b, pc, kc, jc, nc, bp.data());
            for (size_type ic = 0; ic < m; ic += Blk::MC) {
                const size_type mc = std::min(Blk::MC, m - ic);
                pack_a<Blk>(a, ic, mc, pc, kc, ap.data());
                for (size_type jr = 0; jr < nc; jr += NR) {
                    const size_type nr = std::min(NR, nc - jr);
                    for (size_type ir = 0; ir < mc; ir += MR) {
                        const size_type mr = std::min(MR, mc - ir);
                        T acc[MR][NR] = {};
                        // 第 ir/MR 条横条从 ap[ir*kc] 开始，第 jr/NR 条竖条从 bp[jr*kc] 开始
                        micro_kernel<Blk>(kc, ap.data() + ir * kc, bp.data() + jr * kc, acc);
                        for (size_type i = 0; i < mr; ++i)
                            for (size_type j = 0; j < nr; ++j) c(ic + ir + i, jc + jr + j) += alpha * acc[i][j];
                    }
                }
            }
        }
    }
}

// C += alpha · A · B，只遍历 A、B 的结构非零元
template <class C, class S, class E1, class E2>
void gemm_visit(C& c, const S& alpha, const matrix_expression<E1>& ae, const matrix_expression<E2>& be) {
    using T = promote_t<S, promote_t<typename E1::value_type, typename E2::value_type>>;
    const E1& a = ae();
    const E2& b = be();
    MUBLAS_CHECK_SIZE(a.size2(), b.size1());
    MUBLAS_CHECK_SIZE(c.size1(), a.size1());
    MUBLAS_CHECK_SIZE(c.size2(), b.size2());
    for (size_type i = 0; i < a.size1(); ++i)
        a.visit_row(i, [&](size_type k, const auto& av) {
            const T s = T(alpha) * T(av);
            if (s == T()) return;
            b.visit_row(k, [&](size_type j, const auto& bv) { c(i, j) += s * T(bv); });
        });
}

// 按存储类别选择内核：两侧都稠密用分块内核，否则用访问者内核
template <class C, class S, class E1, class E2>
void gemm(C& c, const S& alpha, const matrix_expression<E1>& a, const matrix_expression<E2>& b) {
    if constexpr (is_dense_v<typename E1::storage_category> && is_dense_v<typename E2::storage_category>)
        gemm_blocked(c, alpha, a, b);
    else
        gemm_visit(c, alpha, a, b);
}

}  // namespace detail
}  // namespace mublas
