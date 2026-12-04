//! The identity a per-thread cache keys on. A cache that outlives the model it was made for (a thread's, in a process
//! that solves one scene after another) must not key on the model's address: a later model can be laid at the address
//! of a dropped one, and the cache would then read the old model's indices into the new one.
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(1);

/// A number no other value of this process carries. Made new by `default` and by `clone` (a copy may be changed apart
/// from its source); never zero, so a cache starts at zero with nothing kept. Equal to every other `Uid`: it names a
/// value, it is no part of what the value says.
#[derive(Debug)]
pub struct Uid(u64);

impl Uid {
    #[inline]
    pub fn get(&self) -> u64 {
        self.0
    }
}

impl Default for Uid {
    fn default() -> Self {
        Uid(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl Clone for Uid {
    fn clone(&self) -> Self {
        Uid::default()
    }
}

impl PartialEq for Uid {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::Uid;

    #[test]
    fn uid_is_new_per_value_and_per_copy() {
        let (a, b) = (Uid::default(), Uid::default());
        let c = a.clone();
        assert!(a.get() != 0 && a.get() != b.get() && c.get() != a.get() && c.get() != b.get());
        assert!(a == b, "the identity is no part of the value");
    }
}
