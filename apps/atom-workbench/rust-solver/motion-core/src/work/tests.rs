use super::*;

/// Counts add, accumulate, repeat and sum in the iterator's order; the constants are the measure's (spec §5).
#[test]
fn work_counts_add_and_repeat() {
    let mut w = Work(1.5) + Work(2.0);
    assert_eq!(w, Work(3.5));
    w += Work(0.5);
    assert_eq!(w, Work(4.0));
    assert_eq!(w * 2.5, Work(10.0));
    let sum: Work = [Work(1e16), Work(1.0), Work(-1e16)].into_iter().sum();
    assert_eq!(sum, Work((1e16 + 1.0) - 1e16), "the sum is the fold in the iterator's order");
    assert_eq!((COMPLEX, MOVED, DIVISION, ELEMENTARY), (4.0, 2.0, 4.0, 16.0));
}
