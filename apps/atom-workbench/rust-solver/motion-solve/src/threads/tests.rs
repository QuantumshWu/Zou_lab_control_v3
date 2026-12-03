use super::*;

/// A cache record as the system lays it out (`under_last_level`'s documentation): one group per (group, mask).
fn record(level: u8, kind: u32, groups: &[(u16, u64)], count_field: u16) -> Vec<u8> {
    let size = 40 + 16 * groups.len().max(1);
    let mut b = vec![0u8; size];
    b[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
    b[4..8].copy_from_slice(&(size as u32).to_le_bytes());
    b[8] = level;
    b[16..20].copy_from_slice(&kind.to_le_bytes());
    b[38..40].copy_from_slice(&count_field.to_le_bytes());
    for (g, &(group, mask)) in groups.iter().enumerate() {
        b[40 + 16 * g..48 + 16 * g].copy_from_slice(&mask.to_le_bytes());
        b[48 + 16 * g..50 + 16 * g].copy_from_slice(&group.to_le_bytes());
    }
    b
}

/// The Core Ultra 7 265H as its system reports it (the LIMIT_S topology print): per-core and per-cluster L2s, one L3
/// over 0x3FFF, the two low-power cores (0xC000) under an L2 only, and an instruction cache of level 1 -- 14 workers.
/// Two dies each with its own L3 count every core under either; no records, none.
#[test]
fn the_workers_are_the_cores_under_the_last_level_cache() {
    let mut hybrid = Vec::new();
    for mask in [0x1u64, 0x2, 0x3C, 0x3C0, 0x400, 0x800, 0x1000, 0x2000, 0xC000] {
        hybrid.extend(record(2, CACHE_UNIFIED, &[(0, mask)], 1));
    }
    hybrid.extend(record(3, CACHE_UNIFIED, &[(0, 0x3FFF)], 1));
    hybrid.extend(record(1, 1, &[(0, 0x1)], 1));
    assert_eq!(under_last_level(&hybrid), 14);

    let mut dies = Vec::new();
    dies.extend(record(3, CACHE_UNIFIED, &[(0, 0xFF)], 0));
    dies.extend(record(3, CACHE_UNIFIED, &[(0, 0xFF00)], 0));
    dies.extend(record(2, CACHE_UNIFIED, &[(0, 0xFFFF)], 0));
    assert_eq!(under_last_level(&dies), 16);

    let groups = record(3, CACHE_UNIFIED, &[(0, u64::MAX), (1, 0xF)], 2);
    assert_eq!(under_last_level(&groups), 68);

    assert_eq!(under_last_level(&[]), 0);
}

/// This machine's count, printed (14 on the 265H), and never zero.
#[test]
fn this_machine_has_workers() {
    let n = workers();
    eprintln!("workers {n}");
    assert!(n >= 1);
}
