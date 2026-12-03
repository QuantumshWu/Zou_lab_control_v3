use super::*;
use super::LegacyNode as Node;





/// Every node made counts once in `nodes_made`.
#[test]
fn node_nodes_made_counts() {
    let before = nodes_made();
    let _a = Node::empty([0.0; 3], [0.0; 3], 0.0, 1, vec![0.0], 1);
    let _b = Node::empty([0.0; 3], [0.0; 3], 0.0, 1, vec![0.0], 1);
    // Other tests may make nodes concurrently: at least these two.
    assert!(nodes_made() >= before + 2);
}


/// A class's wave number is the middle and its spread the half width of its elements' ω/c; ω ≤ 0 elements are not in
/// it; none without any ω > 0.
#[test]
fn node_class_of_frequencies() {
    let c = motion_core::units::SPEED_OF_LIGHT;
    let class = Class::of(&[2.0 * c, -1.0, 0.0, 4.0 * c], 0.5).unwrap();
    assert_eq!(class, Class { wave_number: 3.0, spread: 1.0, absorbed: 0.5 });
    assert!(Class::of(&[0.0, -3.0], 0.5).is_none());
}
