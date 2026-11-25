//! The laying of the table pieces (spec `13_node.md` §2.2–§3; judgement "表的片作不作废", `20_ownership.md` §2):
//! a piece is laid to the budget share by its interpolation bound; not held, it is halved; where its Neumann ratio no
//! longer falls (a true singularity), or r_p is infinite, or x ≥ 1, the piece is void.

/// The verdict on one piece (skeleton-added).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lay {
    /// Held within its share.
    Keep,
    /// Not held: halve it.
    Halve,
    /// Void: its nodes take the point fold ("表拒").
    Void,
}

/// The verdict on a piece from its r_p, its x = r_p·(‖ΔG‖ + |ΔE|), its interpolation bound against the share, and
/// whether its Neumann ratio still falls against the parent piece's (spec §2.2, §3). Owner: judgement "表的片作不作废".
/// Guarantee: Void exactly when r_p is infinite, x ≥ 1, or the ratio stopped falling; Keep when the bound is within the
/// share; else Halve. Work: 4.
pub(crate) fn lay(r_p: f64, x: f64, bound: f64, share: f64, ratio_falls: bool) -> Lay {
    todo!()
}
