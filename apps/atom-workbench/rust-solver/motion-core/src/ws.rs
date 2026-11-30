//! LIMIT-K round 7 (item 1), research: the node's matrices on per-thread resident storage (ZLC_K7WS).
//!
//! The allocator's lock sits on the blocks of 16 KiB and more (§42.1): a node's matrices. Here a matrix's storage is
//! taken from the calling thread's bank (by size class, a power of two of elements) and goes back to the bank of the
//! thread where it is let go: a temporary on the thread that made it (`WMat`'s drop), a node's kept matrices on the
//! thread that drops the node (the walker), from where they go to one shared return shelf that the making threads
//! draw on when their own bank has none of the class. No call reaches the allocator once the banks hold a node's
//! worth, but for the shelf's own lock (one per kept matrix, uncontended in practice). Off: plain `Mat::zeros`.

use crate::{dense::Mat, complex::C64};
use std::cell::RefCell;
use std::sync::Mutex;

const CLASSES: usize = 26;
/// Buffers a thread keeps per class; the shared shelf's per class.
const KEEP: usize = 48;
const SHELF: usize = 512;

thread_local! {
    static BANK: RefCell<Vec<Vec<Vec<C64>>>> = RefCell::new(vec![Vec::new(); CLASSES]);
}
static RETURNED: Mutex<Vec<Vec<Vec<C64>>>> = Mutex::new(Vec::new());

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K7WS").is_ok())
}

fn class(n: usize) -> usize {
    (n.max(1).next_power_of_two().trailing_zeros() as usize).min(CLASSES - 1)
}

/// A buffer of capacity ≥ n (empty).
pub fn take_buf(n: usize) -> Vec<C64> {
    if !on() {
        return Vec::with_capacity(n);
    }
    let c = class(n);
    if c == CLASSES - 1 && n > (1 << c) {
        return Vec::with_capacity(n);
    }
    if let Ok(Some(mut v)) = BANK.try_with(|b| b.borrow_mut()[c].pop()) {
        v.clear();
        return v;
    }
    {
        let mut r = RETURNED.lock().unwrap();
        if r.len() == CLASSES {
            if let Some(mut v) = r[c].pop() {
                v.clear();
                return v;
            }
        }
    }
    Vec::with_capacity(1 << c)
}

/// The storage back to this thread's bank (or the shelf, or the allocator).
pub fn give_buf(v: Vec<C64>) {
    if !on() {
        return;
    }
    let cap = v.capacity();
    if cap == 0 || !cap.is_power_of_two() {
        return;
    }
    let c = class(cap);
    if (1usize << c) != cap {
        return;
    }
    let v = match BANK.try_with(|b| {
        let mut b = b.borrow_mut();
        if b[c].len() < KEEP {
            b[c].push(v);
            None
        } else {
            Some(v)
        }
    }) {
        Ok(None) => return,
        Ok(Some(v)) => v,
        Err(_) => return,
    };
    let mut r = RETURNED.lock().unwrap();
    if r.len() != CLASSES {
        r.resize_with(CLASSES, Vec::new);
    }
    if r[c].len() < SHELF {
        r[c].push(v);
    }
}

/// A matrix whose storage returns to the bank when it drops (`into_mat` keeps it).
pub struct WMat(pub Mat);

impl std::ops::Deref for WMat {
    type Target = Mat;
    fn deref(&self) -> &Mat {
        &self.0
    }
}
impl std::ops::DerefMut for WMat {
    fn deref_mut(&mut self) -> &mut Mat {
        &mut self.0
    }
}
impl Drop for WMat {
    fn drop(&mut self) {
        if on() {
            give_buf(std::mem::take(&mut self.0.data));
        }
    }
}
impl WMat {
    pub fn into_mat(mut self) -> Mat {
        std::mem::take(&mut self.0)
    }
}

/// rows × cols of noughts.
pub fn zeros(rows: usize, cols: usize) -> WMat {
    if !on() {
        return WMat(Mat::zeros(rows, cols));
    }
    let mut v = take_buf(rows * cols);
    v.resize(rows * cols, C64::ZERO);
    WMat(Mat { rows, cols, data: v })
}

/// A·B (`Mat::mul`'s kernel, bit for bit).
pub fn mul(a: &Mat, b: &Mat) -> WMat {
    let mut o = zeros(0, 0);
    if on() {
        o.0.data = take_buf(a.rows * b.cols);
    }
    Mat::mul_into(a, b, &mut o.0);
    o
}

/// A copy.
pub fn copy(a: &Mat) -> WMat {
    if !on() {
        return WMat(a.clone());
    }
    let mut v = take_buf(a.data.len());
    v.extend_from_slice(&a.data);
    WMat(Mat { rows: a.rows, cols: a.cols, data: v })
}

/// A†.
pub fn adjoint(a: &Mat) -> WMat {
    let mut o = zeros(a.cols, a.rows);
    for i in 0..a.rows {
        for j in 0..a.cols {
            o.0.data[j * a.rows + i] = a.data[i * a.cols + j].conj();
        }
    }
    o
}

/// A matrix let go: its storage to the bank.
pub fn give(m: Mat) {
    if on() {
        give_buf(m.data);
    }
}
