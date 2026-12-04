//! The derivative's raw material of a node (spec `16_refold_paths.md` §9.3 F2; owner of "相邻节点交接的导数原料
//! Rates", `20_ownership.md` §1): what the node's own L̂̇ is made of and what its neighbours' L̂̈ difference. Handed to
//! nodes k − 1 and k + 1; the L̂̇, Fold and Sector are not.
//!
//! At the node's t, ∇_v = v·∇ along the path's velocity, the beats composed as Σ_k e^{−iΩ_k t} (the crate's sign):
//! - Ġ_lab = Σ_k e^{−iΩ_k t}(−iΩ_k Ĝ_k + a_k) − (i/2)Σ_c(∇_vL_c†L_c + L_c†∇_vL_c), a_k = ∇_vH_k (the node's ∂_iH_eff
//!   per slot; the decay's beats are in Ĝ_k's own slots, its motion comes through the channels);
//! - L_c = Σ_k e^{−iΩ_k t}L_c⁽ᵏ⁾, L̇_c = Σ_k e^{−iΩ_k t}(−iΩ_k L_c⁽ᵏ⁾ + ℓ_c⁽ᵏ⁾), ℓ_c⁽ᵏ⁾ = ∇_vL_c⁽ᵏ⁾;
//! - kept per slot without its phase: Ĝ_k, a_k and the decay's Γ_k; per channel component L_c⁽ᵏ⁾ and ℓ_c⁽ᵏ⁾ -- the
//!   amplitudes the neighbours' L̈ differences (`Sector::second_derivative_op`).

use crate::node::Node;
use motion_core::C64;

/// One beat component of a channel as the node holds it (`Node::component`): its slot and its elements (row,
/// column) with their values and gradients, in the node's order.
#[derive(Clone, Copy, Debug)]
pub struct PartView<'a> {
    pub slot: usize,
    pub at: &'a [(u16, u16)],
    pub value: &'a [C64],
    pub grad: &'a [[C64; 3]],
}

impl PartView<'_> {
    /// The value at each place of `pattern` (row-major ascending), nought where the component has no element: the
    /// dense matrix's numbers there, read without making it (round 17).
    pub fn value_on(&self, pattern: &[(usize, usize)]) -> Vec<C64> {
        self.on(pattern, |e| self.value[e])
    }

    fn on(&self, pattern: &[(usize, usize)], f: impl Fn(usize) -> C64) -> Vec<C64> {
        let mut out = vec![C64::ZERO; pattern.len()];
        for (e, &(b, a)) in self.at.iter().enumerate() {
            if let Ok(k) = pattern.binary_search(&(b as usize, a as usize)) {
                out[k] = f(e);
            }
        }
        out
    }

    /// The places (row, column) where the value, or the gradient along axis i, is nonzero (`which` none: the value).
    pub fn nonzero(&self, which: Option<usize>) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.at.iter().enumerate().filter(move |&(e, _)| match which {
            None => self.value[e] != C64::ZERO,
            Some(i) => self.grad[e][i] != C64::ZERO,
        }).map(|(_, &(b, a))| (b as usize, a as usize))
    }
}

/// A channel as the node holds it, sparse: per (class, emission axis) its components, in `Node::channels`' order (the
/// classes in order, each class's components in order, a channel opened at its first component) -- the same channels
/// without the n × n matrices `Node::channels` makes on each call (round 17: a reference node's live heap).
#[derive(Clone, Debug)]
pub struct ChannelView<'a> {
    pub class: usize,
    pub axis: usize,
    pub parts: Vec<PartView<'a>>,
}

/// The node's channels, sparse (`ChannelView`). Work: none counted (views).
pub fn channel_views(node: &Node) -> Vec<ChannelView<'_>> {
    let mut out: Vec<ChannelView<'_>> = Vec::new();
    for (ci, class) in node.classes().iter().enumerate() {
        for k in 0..class.components.len() {
            let (c, value, grad) = node.component(ci, k);
            debug_assert!(
                {
                    let mut seen: Vec<(u16, u16)> = c.entries.clone();
                    seen.sort_unstable();
                    seen.windows(2).all(|w| w[0] != w[1])
                },
                "a component's elements at distinct places"
            );
            let at = match out.iter().position(|ch| ch.class == ci && ch.axis == c.axis as usize) {
                Some(i) => i,
                None => {
                    out.push(ChannelView { class: ci, axis: c.axis as usize, parts: Vec::new() });
                    out.len() - 1
                }
            };
            out[at].parts.push(PartView { slot: c.slot as usize, at: &c.entries, value, grad });
        }
    }
    out
}

/// The union of places, row-major ascending.
pub fn union(places: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut at: Vec<(usize, usize)> = places.collect();
    at.sort_unstable();
    at.dedup();
    at
}

