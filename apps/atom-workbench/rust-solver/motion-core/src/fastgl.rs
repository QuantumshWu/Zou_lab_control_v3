//! FastGL: the n-point Gauss–Legendre nodes and weights for n > 100 in O(1) per node and without iteration, by the
//! asymptotic expansions of I. Bogaert, "Iteration-free computation of Gauss–Legendre quadrature nodes and weights",
//! SIAM J. Sci. Comput. 36 (2014) A1008–A1026 (spec `10_core.md` §4), translated from his FastGL (fastgl.cpp, 2014).
//!
//! # The rule
//! Node k = 1 … ⌈n/2⌉ of the rule of n nodes lies at x = cos θ_k (the others by the symmetry x → −x, exactly), and with
//! w = 1/(n + ½), ν_k the k-th zero of J₀ and α = wν_k,
//! ```text
//!   θ_k = α + w α V [F₁(α²) + V² F₂(α²) + V⁴ F₃(α²)],
//!   w_k = 2w sin α / (B_k ν_k [1 + V² (W₁(α²) + V² W₂(α²) + V⁴ W₃(α²))]),   V = w² ν_k/sin α,  B_k = J₁(ν_k)²,
//! ```
//! F_m and W_m the paper's functions of the asymptotic expansion of P_n in Bessel functions, each a polynomial in α² by
//! Chebyshev interpolation on [0, (π/2)²] (FastGL's coefficients). ν_k is McMahon's expansion past k = 20 and a table
//! below, J₁(ν_k)² its own expansion in 1/(k − ¼) past k = 21 and a table below (both tables 50 digits, rounded once).
//! The expansion's remainder falls with n and reaches the round-off from n = 101 on (FastGL's bound). The node is
//! written x = sin(π(n + 1 − 2k)/(2n + 1) − δ), δ = θ_k − π(k − ¼)/(n + ½) made of its small parts alone (the zero's
//! offset from (k − ¼)π and the series): cos θ_k would lose x's relative digits near the middle, where x is small.
//!
//! # FastGL's license
//! The formulas' polynomial coefficients and the expansions of ν_k and J₁(ν_k)² are FastGL's, under its license:
//!
//! Copyright (c) 2014, Ignace Bogaert
//! All rights reserved.
//!
//! Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
//! following conditions are met:
//!
//! 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
//!    disclaimer.
//! 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
//!    following disclaimer in the documentation and/or other materials provided with the distribution.
//!
//! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
//! INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
//! DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
//! SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//! SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
//! WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
//! OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

use std::f64::consts::PI;

/// The offsets of J₀'s first zeros from (k − ¼)π, ν_k − (k − ¼)π, k = 1 … 20 (50 digits, rounded once).
const OFFSETS: [f64; 20] = [
    0.04863106750342784,
    0.022290966504172484,
    0.014348115539080811,
    0.010561988052556969,
    0.008352603936268065,
    0.006906209769611422,
    0.005886218148154599,
    0.005128465428405139,
    0.004543413129563959,
    0.004078095931491043,
    0.003699187483291371,
    0.003384673983973428,
    0.0031194313583755044,
    0.0028927263170733285,
    0.0026967312123637515,
    0.0025256033585736677,
    0.002374893485959285,
    0.002241153801149329,
    0.0021216712723189117,
    0.0020142818287534232,
];

/// J₁(ν_k)² at J₀'s first zeros, k = 1 … 21 (50 digits, rounded once).
const J1_SQUARED: [f64; 21] = [
    0.2695141239419169,
    0.11578013858220369,
    0.07368635113640822,
    0.05403757319811628,
    0.04266142901724309,
    0.0352421034909961,
    0.030021070103054673,
    0.02614739149530809,
    0.023159121824691393,
    0.02078382912226786,
    0.01885045066931767,
    0.017246157569665008,
    0.0158935181059236,
    0.01473762609647219,
    0.013738465145387117,
    0.012866181737615133,
    0.012098051548626797,
    0.011416471224491609,
    0.010807592791180204,
    0.010260372926280762,
    0.009765897139791051,
];

/// ν_k − (k − ¼)π (k from 1): the table, or McMahon's expansion in 1/((k − ¼)π) (FastGL `besseljzero`).
fn offset(k: usize) -> f64 {
    if k <= OFFSETS.len() {
        return OFFSETS[k - 1];
    }
    let r = 1.0 / (PI * (k as f64 - 0.25));
    let r2 = r * r;
    r * (0.125
        + r2 * (-0.807291666666666666666666666667e-1
            + r2 * (0.246028645833333333333333333333
                + r2 * (-1.82443876720610119047619047619
                    + r2 * (25.3364147973439050099206349206 + r2 * (-567.644412135183381139802038240 + r2 * (18690.4765282320653831636345064 + r2 * (-8.49353580299148769921876983660e5 + r2 * 5.09225462402226769498681286758e7))))))))
}

/// J₁(ν_k)² (k from 1): the table, or its expansion in 1/(k − ¼) (FastGL `besselj1squared`).
fn j1_squared(k: usize) -> f64 {
    if k <= J1_SQUARED.len() {
        return J1_SQUARED[k - 1];
    }
    let x = 1.0 / (k as f64 - 0.25);
    let x2 = x * x;
    x * (0.202642367284675542887706901841
        + x2 * x2
            * (-0.303380429711290253026202643516e-3
                + x2 * (0.198924364245969295201137972743e-3
                    + x2 * (-0.228969902772111653038747229723e-3
                        + x2 * (0.433710719130746277915572905025e-3
                            + x2 * (-0.123632349727175414724737657367e-2 + x2 * (0.496101423268883102872271417616e-2 + x2 * (-0.266837393702323757700998557826e-1 + x2 * 0.185395398206345628711318848386))))))))
}

/// Node k (1 … ⌈n/2⌉, from x = 1 inwards) of the rule of n > 100 nodes by the expansion (module documentation; FastGL
/// `GLPairS`): (x, weight).
fn expanded(n: usize, k: usize) -> (f64, f64) {
    let w = 1.0 / (n as f64 + 0.5);
    let off = offset(k);
    let nu = PI * (k as f64 - 0.25) + off;
    let theta = w * nu;
    let x = theta * theta;
    let b = j1_squared(k);
    // The nodes' interpolants (FastGL: SF1T, SF2T, SF3T) ...
    let sf1 = (((((-1.29052996274280508473467968379e-12 * x + 2.40724685864330121825976175184e-10) * x - 3.13148654635992041468855740012e-8) * x + 0.275573168962061235623801563453e-5) * x - 0.148809523713909147898955880165e-3) * x + 0.416666666665193394525296923981e-2) * x
        - 0.416666666666662959639712457549e-1;
    let sf2 = (((((2.20639421781871003734786884322e-9 * x - 7.53036771373769326811030753538e-8) * x + 0.161969259453836261731700382098e-5) * x - 0.253300326008232025914059965302e-4) * x + 0.282116886057560434805998583817e-3) * x - 0.209022248387852902722635654229e-2) * x
        + 0.815972221772932265640401128517e-2;
    let sf3 = (((((-2.97058225375526229899781956673e-8 * x + 5.55845330223796209655886325712e-7) * x - 0.567797841356833081642185432056e-5) * x + 0.418498100329504574443885193835e-4) * x - 0.251395293283965914823026348764e-3) * x + 0.128654198542845137196151147483e-2) * x
        - 0.416012165620204364833694266818e-2;
    // ... and the weights' (WSF1T, WSF2T, WSF3T).
    let wsf1 = ((((((((-2.20902861044616638398573427475e-14 * x + 2.30365726860377376873232578871e-12) * x - 1.75257700735423807659851042318e-10) * x + 1.03756066927916795821098009353e-8) * x - 4.63968647553221331251529631098e-7) * x + 0.149644593625028648361395938176e-4) * x
        - 0.326278659594412170300449074873e-3)
        * x
        + 0.436507936507598105249726413120e-2)
        * x
        - 0.305555555555553028279487898503e-1)
        * x
        + 0.833333333333333302184063103900e-1;
    let wsf2 = (((((((3.63117412152654783455929483029e-12 * x + 7.67643545069893130779501844323e-11) * x - 7.12912857233642220650643150625e-9) * x + 2.11483880685947151466370130277e-7) * x - 0.381817918680045468483009307090e-5) * x + 0.465969530694968391417927388162e-4) * x
        - 0.407297185611335764191683161117e-3)
        * x
        + 0.268959435694729660779984493795e-2)
        * x
        - 0.111111111111214923138249347172e-1;
    let wsf3 = (((((((2.01826791256703301806643264922e-9 * x - 4.38647122520206649251063212545e-8) * x + 5.08898347288671653137451093208e-7) * x - 0.397933316519135275712977531366e-5) * x + 0.200559326396458326778521795392e-4) * x - 0.422888059282921161626339411388e-4) * x
        - 0.105646050254076140548678457002e-3)
        * x
        - 0.947969308958577323145923317955e-4)
        * x
        + 0.656966489926484797412985260842e-2;
    let nu_over_sin = nu / theta.sin();
    let b_nu_over_sin = b * nu_over_sin;
    let w_inv_sinc = w * w * nu_over_sin;
    let wis2 = w_inv_sinc * w_inv_sinc;
    // θ_k less π(k − ¼)/(n + ½) of its small parts alone: the zero's offset and the series.
    let delta = w * off + w * theta * w_inv_sinc * (sf1 + wis2 * (sf2 + wis2 * sf3));
    let node = if 2 * k - 1 == n { 0.0 } else { (PI * (n + 1 - 2 * k) as f64 / (2 * n + 1) as f64 - delta).sin() };
    let denominator = b_nu_over_sin + b_nu_over_sin * wis2 * (wsf1 + wis2 * (wsf2 + wis2 * wsf3));
    (node, 2.0 * w / denominator)
}

/// The k-th node (1-based from the largest, k ≤ n) of the n-point rule and its weight, (x_k, w_k). Precondition:
/// n > 100. Guarantee: to round-off (Bogaert §4): nodes within a few of their ulps, weights within a few ε of the
/// largest. Work: a fixed count of real operations and two `ELEMENTARY`, independent of n.
pub(crate) fn node(n: usize, k: usize) -> (f64, f64) {
    debug_assert!(n > 100 && (1..=n).contains(&k), "node {k} of the expanded rule of {n}");
    if 2 * k - 1 <= n {
        expanded(n, k)
    } else {
        let (x, w) = expanded(n, n + 1 - k);
        (-x, w)
    }
}
