use super::*;

#[test]
fn a_stretch_is_the_join_of_its_pieces_and_independent_of_the_reads() {
    let lattice = 0.8;
    // A step of 0.3 that is no power-of-two part of the lattice: every end a bridge.
    let mut stepped = Brownian::new(7, 3, lattice);
    let (mut w, mut pieces) = ([0.0; 3], Vec::new());
    for i in 0..10 {
        let (a, b) = (0.3 * i as f64, 0.3 * (i + 1) as f64);
        let (dw, dz, _) = stepped.increment(a, b);
        pieces.push(([dw, dz], a, b));
        for k in 0..3 {
            w[k] += dw[k];
        }
    }
    let whole = join(&pieces);
    let (dw, dz, _) = Brownian::new(7, 3, lattice).increment(0.0, 3.0);
    for k in 0..3 {
        assert!((dw[k] - w[k]).abs() < 1e-12 && (dw[k] - whole[0][k]).abs() < 1e-12, "{dw:?} {w:?}");
        assert!((dz[k] - whole[1][k]).abs() < 1e-12, "{dz:?} {:?}", whole[1]);
    }
    // Twice the step on the same path: the same increments at the shared ends.
    let (dw2, _, _) = Brownian::new(7, 3, lattice).increment(0.6, 1.2);
    let (d1, _, _) = Brownian::new(7, 3, lattice).increment(0.6, 0.9);
    let (d2, _, _) = Brownian::new(7, 3, lattice).increment(0.9, 1.2);
    for k in 0..3 {
        assert!((dw2[k] - d1[k] - d2[k]).abs() < 1e-12);
    }
}

#[test]
fn the_increments_have_the_brownian_variances() {
    let (t0, t1) = (0.35, 1.1);
    let h = t1 - t0;
    let (mut vw, mut vz, mut cross) = (0.0, 0.0, 0.0);
    let n = 4000;
    for trajectory in 0..n {
        let (dw, dz, _) = Brownian::new(11, trajectory, 0.5).increment(t0, t1);
        for k in 0..3 {
            vw += dw[k] * dw[k];
            vz += dz[k] * dz[k];
            cross += dw[k] * dz[k];
        }
    }
    let m = 3.0 * n as f64;
    // Five standard errors of a variance estimate, √(2/m).
    let tol = 5.0 * (2.0 / m).sqrt();
    assert!((vw / m / h - 1.0).abs() < tol, "{}", vw / m / h);
    assert!((vz / m / (h * h * h / 12.0) - 1.0).abs() < tol, "{}", vz / m / (h * h * h / 12.0));
    let rho = (cross / m) / (h * (h * h * h / 12.0)).sqrt();
    assert!(rho.abs() < 5.0 / m.sqrt(), "{rho}");
}

#[test]
fn a_split_serves_both_children_in_either_order() {
    for first in [2u64, 3, 6, 7, 48, 49] {
        let mut b = Brownian::new(1, 7, 0.8);
        let id = (13 << CELL_SHIFT) | first;
        let mut work = 0.0;
        b.node(id, &mut work);
        let before = work;
        let sibling = b.node(id ^ 1, &mut work);
        assert_eq!(before, work);
        b.node(id + (1 << CELL_SHIFT), &mut work);
        assert_eq!(sibling, b.node(id ^ 1, &mut work));
        assert_eq!(b.branch.nodes.len(), 1 + 2 * first.ilog2() as usize);
    }
}

