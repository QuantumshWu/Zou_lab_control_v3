//! FastGL: the n-point Gauss–Legendre nodes and weights for n > 100 in O(1) per node, by the asymptotic expansions
//! of I. Bogaert, "Iteration-free computation of Gauss–Legendre quadrature nodes and weights", SIAM J. Sci. Comput.
//! 36 (2014) A1008–A1026 (spec `10_core.md` §4). A translation of the original C++ implementation, under its
//! license:
//!
//! ```text
//! Copyright (c) 2014, Ignace Bogaert
//! All rights reserved.
//!
//! Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
//! following conditions are met:
//!
//! 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
//!    following disclaimer.
//!
//! 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
//!    following disclaimer in the documentation and/or other materials provided with the distribution.
//!
//! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
//! INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//! DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
//! SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//! SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
//! WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
//! USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//! ```
//!
//! (Skeleton: the license text is to be checked against the original's when the translation is written.)

/// The k-th node (1-based, k ≤ n) of the n-point rule and its weight, (x_k, w_k). Precondition: n > 100.
/// Guarantee: to round-off (Bogaert §4). Work: a fixed count of real operations and two `ELEMENTARY`, independent of n.
pub(crate) fn node(n: usize, k: usize) -> (f64, f64) {
    todo!()
}
