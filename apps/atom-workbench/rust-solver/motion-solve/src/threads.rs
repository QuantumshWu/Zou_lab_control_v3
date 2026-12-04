//! The solve's threads (`FINAL_8state_pipeline.md` §2.11): one pool, as many workers as the machine has compute cores,
//! by the cores the system reports, no mask written in.
//!
//! - **Which cores**: those under a cache of the deepest level the machine has (its last-level cache). On a hybrid
//!   processor the performance and efficiency cores share it and the low-power cores sit outside it: measured here
//!   (Core Ultra 7 265H, 6 + 8 + 2 cores, one L3 over logical processors 0–13), 14 workers are 1.3–1.8 times faster
//!   than the 6 performance cores alone; 14 and 16 cannot be told apart (GAP §10's interleaved rounds, 12–16; the
//!   release tree, PGC3D three pairs and tilt2 two, 14 against 16 -- FINAL §2.11's correction of GAP §4's first pass,
//!   which had 16 slower): leaving the low-power cores out neither gains nor loses measurably; the rule is the
//!   last-level cache's. Where every core is under such a cache (a processor of one kind, or several dies each with
//!   its own) every core counts.
//! - **Where the system cannot say** (the call fails, or names no core), every logical processor counts
//!   (`std::thread::available_parallelism`).
//!
//! The count changes no result: the runs are bit for bit the same whatever the threads (`solve`'s guarantee).

use std::sync::OnceLock;

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

/// The solve's pool, made at its first use with `workers()` threads.
pub(crate) fn pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers())
            .thread_name(|i| format!("motion-solve-{i}"))
            .build()
            .expect("the solve's thread pool")
    })
}

/// The workers: the logical processors under the last-level cache (module documentation).
pub(crate) fn workers() -> usize {
    let every = std::thread::available_parallelism().map_or(1, |n| n.get());
    match caches() {
        Some(records) => match under_last_level(&records) {
            0 => every,
            n => n,
        },
        None => every,
    }
}

/// The relationship of a record of `GetLogicalProcessorInformationEx` that describes a cache.
const RELATION_CACHE: u32 = 2;
/// PROCESSOR_CACHE_TYPE: unified, instruction, data, trace; the instruction and trace caches hold no data.
const CACHE_UNIFIED: u32 = 0;
const CACHE_DATA: u32 = 2;

/// The system's cache records (`SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`, RelationCache), as bytes; none where it
/// cannot say.
#[cfg(windows)]
fn caches() -> Option<Vec<u8>> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let mut length = 0u32;
    // SAFETY: a null buffer with length 0 asks for the length only.
    unsafe { GetLogicalProcessorInformationEx(RELATION_CACHE, std::ptr::null_mut(), &mut length) };
    if length == 0 {
        return None;
    }
    // u64 words: the records are 8-byte aligned.
    let mut words = vec![0u64; (length as usize).div_ceil(8)];
    // SAFETY: the buffer holds `length` bytes, as the call was told.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_CACHE, words.as_mut_ptr().cast(), &mut length) };
    if ok == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(length as usize).collect();
    Some(bytes)
}

#[cfg(not(windows))]
fn caches() -> Option<Vec<u8>> {
    None
}

/// The logical processors under a data cache of the deepest level in `records` (the cache records' bytes): per record
/// Relationship (u32), Size (u32), then CACHE_RELATIONSHIP -- Level (u8) at 8, Type (u32) at 16, GroupCount (u16) at
/// 38 (0 on systems before it was added: one group), and GROUP_AFFINITY {Mask (u64), Group (u16), 6 reserved} from
/// 40. 0 where no record parses.
fn under_last_level(records: &[u8]) -> usize {
    let u16_at = |b: &[u8], o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]]));
    let u32_at = |b: &[u8], o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    let u64_at = |b: &[u8], o: usize| b.get(o..o + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap()));
    // (level, group, mask) of each data cache.
    let mut found: Vec<(u8, u16, u64)> = Vec::new();
    let mut offset = 0;
    while let (Some(relation), Some(size)) = (u32_at(records, offset), u32_at(records, offset + 4)) {
        let record = &records[offset..records.len().min(offset + size as usize)];
        if size == 0 {
            break;
        }
        offset += size as usize;
        let (Some(&level), Some(kind)) = (record.get(8), u32_at(record, 16)) else { continue };
        if relation != RELATION_CACHE || !(kind == CACHE_UNIFIED || kind == CACHE_DATA) {
            continue;
        }
        let groups = u16_at(record, 38).unwrap_or(0).max(1) as usize;
        for g in 0..groups {
            if let (Some(mask), Some(group)) = (u64_at(record, 40 + 16 * g), u16_at(record, 48 + 16 * g)) {
                found.push((level, group, mask));
            }
        }
    }
    let Some(deepest) = found.iter().map(|f| f.0).max() else { return 0 };
    let mut covered: Vec<(u16, u64)> = Vec::new();
    for &(_, group, mask) in found.iter().filter(|f| f.0 == deepest) {
        match covered.iter_mut().find(|c| c.0 == group) {
            Some(c) => c.1 |= mask,
            None => covered.push((group, mask)),
        }
    }
    covered.iter().map(|c| c.1.count_ones() as usize).sum()
}

#[cfg(test)]
mod tests;
