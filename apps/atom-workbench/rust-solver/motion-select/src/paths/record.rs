//! The value variant's scan record (spec `16_refold_paths.md` §9.9; `17_select.md` §2.2–§2.3): per visited node the
//! loss energy, the trap's force, the path's velocity, D_loc and F̄ there -- what the loss's dual and the
//! temperature's energy rates read per window. The jumps' dipole-force fluctuation is neither read nor booked (the
//! prototype's and V3's, impl-s select.rs l.139–152, V3 select.rs l.185–198: "What the account leaves out ... It is
//! not read"), so nothing is swept back along the path and no map is kept.

use super::read::Read;
use super::site::Site;
use motion_core::{Vec3, Work};
use motion_model::Model;

/// One visited node's record (module text).
#[derive(Clone, Debug)]
pub(crate) struct Record {
    pub t: f64,
    pub energy: f64,
    pub trap_force: Vec3,
    pub velocity: Vec3,
    pub diffusion: Vec3,
    pub mean_force: Vec3,
}

/// The record at a site of the value variant's reading (module text). Work: the scene's, counted.
pub(crate) fn record(site: &Site, read: &Read, model: &Model) -> (Record, Work) {
    let mut work = Work::default();
    let depths = model.depths();
    let (loss, w) = model.scene().loss_energy(&depths, &site.r, &site.kappa, &read.populations);
    work += w;
    let (wells, w) = model.scene().trap_potential(&depths, &site.r);
    work += w;
    let mut trap_force = [0.0; 3];
    for (well, &pg) in wells.iter().zip(read.populations.iter()) {
        for a in 0..3 {
            trap_force[a] -= pg * well.gradient[a];
        }
    }
    let record = Record { t: site.t, energy: loss.energy, trap_force, velocity: site.v, diffusion: read.diffusion, mean_force: read.force };
    (record, work)
}
