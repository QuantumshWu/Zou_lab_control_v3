//! LIMIT-K research only (never committed): the selection's kernel from first principles.
//!
//! - `dump_paths` / `load_paths`: the selection's paths written at full precision (ZLC_KPATHS=prefix), read back by
//!   the research tests (`selk::tests`), so a prototype walks the very nodes the product walked.
//! - `kernel`: the minimal node of the reference (and of any model) on its slow set: the dressed basis, the refill C,
//!   the closed-form fold X1, one map (Lambda_1 and X2 for the sufficiency), the dual and K_f -- dense products on one
//!   block, per-thread buffers, every operation counted (complex multiply-adds).

#![allow(dead_code)]

use crate::paths::{Path, PathSet, Paths};
use motion_core::C64;
use std::io::{BufRead, Write};

pub(crate) mod expo;
pub(crate) mod kernel;
pub(crate) mod scanp;
pub(crate) mod walk;
pub(crate) mod ws;
#[cfg(test)]
mod tests;

/// The paths at full precision (`{:e}` of every f64 is round-trip in Rust).
pub(crate) fn dump_paths(paths: &Paths, tag: &str) {
    let Ok(prefix) = std::env::var("ZLC_KPATHS") else { return };
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("{prefix}_{k}_{tag}.paths.txt");
    let Ok(f) = std::fs::File::create(&name) else { return };
    let mut f = std::io::BufWriter::new(f);
    let opt = |x: Option<f64>| x.map_or("none".to_string(), |v| format!("{v:e}"));
    let _ = writeln!(f, "paths {} spacing {:e} length {:e} late {} run {:e} substeps {} step {:e} memory {:e}", paths.set.paths.len(), paths.spacing, paths.length, opt(paths.late), paths.run, paths.substeps, paths.step, paths.memory);
    let _ = writeln!(f, "windows {}", paths.windows.len());
    for (w, id) in paths.windows.iter().zip(&paths.window_ids) {
        let _ = writeln!(f, "{:e} {:e} {}", w.0, w.1, id);
    }
    for p in &paths.set.paths {
        let _ = writeln!(f, "path walk {} group {} lost {} late {} weight {:e} start {:e} lost_at {} nodes {} history {}", p.walk, p.group, p.lost as u8, p.late as u8, p.weight, p.start, opt(p.lost_at), p.nodes.len(), p.history.len());
        let g: Vec<String> = p.ground.iter().map(|z| format!("{:e} {:e}", z.re, z.im)).collect();
        let _ = writeln!(f, "ground {}", g.join(" "));
        for (t, r, k) in &p.nodes {
            let _ = writeln!(f, "{t:e} {:e} {:e} {:e} {:e} {:e} {:e}", r[0], r[1], r[2], k[0], k[1], k[2]);
        }
        for (t, e, v) in &p.history {
            let _ = writeln!(f, "{t:e} {e:e} {:e} {:e} {:e}", v[0], v[1], v[2]);
        }
    }
    eprintln!("KPATHS written {name}");
}

/// The paths `dump_paths` wrote.
pub(crate) fn load_paths(name: &str) -> Result<Paths, String> {
    let f = std::fs::File::open(name).map_err(|e| format!("{name}: {e}"))?;
    let mut lines = std::io::BufReader::new(f).lines().map(|l| l.unwrap());
    let num = |s: &str| -> f64 { s.parse().unwrap() };
    let head: Vec<String> = lines.next().ok_or("empty")?.split_whitespace().map(String::from).collect();
    let field = |v: &[String], key: &str| -> String { v[v.iter().position(|x| x == key).unwrap() + 1].clone() };
    let opt = |s: String| if s == "none" { None } else { Some(num(&s)) };
    let count: usize = field(&head, "paths").parse().unwrap();
    let spacing = num(&field(&head, "spacing"));
    let length = num(&field(&head, "length"));
    let late = opt(field(&head, "late"));
    let run = num(&field(&head, "run"));
    let substeps: usize = field(&head, "substeps").parse().unwrap();
    let step = num(&field(&head, "step"));
    let memory = num(&field(&head, "memory"));
    let wl: Vec<String> = lines.next().unwrap().split_whitespace().map(String::from).collect();
    let nw: usize = wl[1].parse().unwrap();
    let mut windows = Vec::new();
    let mut window_ids = Vec::new();
    for _ in 0..nw {
        let v: Vec<String> = lines.next().unwrap().split_whitespace().map(String::from).collect();
        windows.push((num(&v[0]), num(&v[1])));
        window_ids.push(v[2].parse().unwrap());
    }
    let mut set = PathSet::default();
    for _ in 0..count {
        let h: Vec<String> = lines.next().unwrap().split_whitespace().map(String::from).collect();
        let nn: usize = field(&h, "nodes").parse().unwrap();
        let nh: usize = field(&h, "history").parse().unwrap();
        let gl: Vec<f64> = lines.next().unwrap().split_whitespace().skip(1).map(num).collect();
        let ground = gl.chunks(2).map(|c| C64::new(c[0], c[1])).collect();
        let mut nodes = Vec::with_capacity(nn);
        for _ in 0..nn {
            let v: Vec<f64> = lines.next().unwrap().split_whitespace().map(num).collect();
            nodes.push((v[0], [v[1], v[2], v[3]], [v[4], v[5], v[6]]));
        }
        let mut history = Vec::with_capacity(nh);
        for _ in 0..nh {
            let v: Vec<f64> = lines.next().unwrap().split_whitespace().map(num).collect();
            history.push((v[0], v[1], [v[2], v[3], v[4]]));
        }
        set.paths.push(Path {
            walk: field(&h, "walk").parse().unwrap(),
            group: field(&h, "group").parse().unwrap(),
            lost: field(&h, "lost") == "1",
            late: field(&h, "late") == "1",
            weight: num(&field(&h, "weight")),
            start: num(&field(&h, "start")),
            nodes,
            ground,
            history,
            lost_at: opt(field(&h, "lost_at")),
        });
    }
    Ok(Paths { set, spacing, length, windows, window_ids, late, run, substeps, step, memory })
}
