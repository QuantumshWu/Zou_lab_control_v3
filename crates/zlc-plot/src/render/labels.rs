//! Label text rules (`rendering.py` `_literal_text`, `_quantity_label`,
//! `_state_label`, `_EXPLICIT_UNIT_SUFFIX`).
//!
//! Producer and operator text is a NAME: its dollar signs are escaped so the
//! text layer never reads them as math. Only the fit catalogue writes math --
//! and a program that reads its labels as mathtext ([`read_labels_as_mathtext`]):
//! there a label's `$...$` is typeset as matplotlib reads text, and a unit's
//! powers are raised.

use std::sync::atomic::{AtomicBool, Ordering};

/// Whether this program's labels are mathtext (off unless it says so).
static MATHTEXT_LABELS: AtomicBool = AtomicBool::new(false);

/// This program's labels -- the quantities' names, the explicit labels and
/// the title -- are mathtext: `$\bar{n}$` is typeset, and a unit's powers are
/// raised (`µm^-1` reads µm⁻¹). For the whole process, called by a program
/// that writes its own labels (the Atom Workbench's plots) before it draws;
/// the lab program never calls it, so its labels stay literal.
pub fn read_labels_as_mathtext() { MATHTEXT_LABELS.store(true, Ordering::Relaxed); }

fn mathtext_labels() -> bool { MATHTEXT_LABELS.load(Ordering::Relaxed) }

/// Producer and operator text, made safe for a text artist: `$` becomes `\$`.
pub fn literal_text(text: &str) -> String { text.replace('$', r"\$") }

/// A label's own text: literal, or as written where labels are mathtext.
fn label_text(text: &str, math: bool) -> String { if math { text.to_owned() } else { literal_text(text) } }

/// A unit symbol as a label shows it: literal, or where labels are mathtext
/// each factor's power raised and the factors joined by a centred dot
/// (`s*m^-1`: s·m⁻¹). The dot is the math font's `\cdot`: text outside `$`
/// is the plot font's alone, which has no U+00B7.
fn unit_text(symbol: &str, math: bool) -> String {
    if !math || !symbol.contains(['^', '*']) { return literal_text(symbol); }
    symbol.split('*').map(|factor| match factor.split_once('^') {
        Some((base, power)) => format!("{}$^{{{}}}$", literal_text(base), literal_text(power)),
        None => literal_text(factor),
    }).collect::<Vec<_>>().join(r"$\cdot$")
}

/// `(?:\[[^\[\]]+\]|\([^()]+\))\s*$`: the label already ends in a bracketed unit.
pub fn has_explicit_unit_suffix(label: &str) -> bool {
    let trimmed = label.trim_end_matches(|c: char| c.is_whitespace());
    let Some(last) = trimmed.chars().last() else { return false };
    let (open, close, forbidden): (char, char, &[char]) = match last {
        ']' => ('[', ']', &['[', ']']),
        ')' => ('(', ')', &['(', ')']),
        _ => return false,
    };
    let body = &trimmed[..trimmed.len() - close.len_utf8()];
    match body.rfind(open) {
        Some(at) => {
            let inner = &body[at + open.len_utf8()..];
            !inner.is_empty() && !inner.contains(forbidden)
        }
        None => false,
    }
}

/// The axis text for one quantity: an explicit label, else the quantity's own
/// name, with the display unit appended unless the label carries one.
/// `name` is the quantity's label (or None for the fallback), `unit` its display unit symbol.
pub fn quantity_label(name: Option<&str>, unit: Option<&str>, fallback: &str, explicit: Option<&str>) -> String {
    quantity_label_as(name, unit, fallback, explicit, mathtext_labels())
}

fn quantity_label_as(name: Option<&str>, unit: Option<&str>, fallback: &str, explicit: Option<&str>, math: bool) -> String {
    let label = match explicit {
        Some(explicit) => {
            if explicit.is_empty() { return String::new(); }
            explicit.to_owned()
        }
        None => label_text(name.filter(|name| !name.is_empty()).unwrap_or(fallback), math),
    };
    let unit = unit.unwrap_or("");
    if unit.is_empty() || unit == "1" { return label; }
    if explicit.is_some() && has_explicit_unit_suffix(&label) { return label; }
    let suffix = format!("({})", unit_text(unit, math));
    if label.trim_end().ends_with(&suffix) { label } else { format!("{label} {suffix}") }
}

/// The text one label shows: the operator's edit, else the authored spec text.
pub fn state_label(edited: Option<&str>, fallback: Option<&str>) -> Option<String> {
    state_label_as(edited, fallback, mathtext_labels())
}

fn state_label_as(edited: Option<&str>, fallback: Option<&str>, math: bool) -> Option<String> {
    edited.or(fallback).map(|text| label_text(text, math))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_literal_unless_the_program_reads_them_as_mathtext() {
        // The lab's: every `$` literal, a unit as it is spelled.
        assert_eq!(quantity_label_as(Some(r"$\bar{n}$"), Some("µm^-1"), "value", None, false), r"\$\bar{n}\$ (µm^-1)");
        assert_eq!(state_label_as(Some("$5"), None, false).as_deref(), Some(r"\$5"));
        // Mathtext labels: the name as written, the unit's powers raised, its factors dotted.
        assert_eq!(quantity_label_as(Some(r"$\bar{n}$"), Some("1"), "value", None, true), r"$\bar{n}$");
        assert_eq!(quantity_label_as(Some("Probability density"), Some("µm^-1"), "value", None, true), "Probability density (µm$^{-1}$)");
        assert_eq!(quantity_label_as(Some("Probability density"), Some("s*m^-1"), "value", None, true), r"Probability density (s$\cdot$m$^{-1}$)");
        assert_eq!(quantity_label_as(Some("$v_x$"), Some("m/s"), "x", None, true), "$v_x$ (m/s)");
        assert_eq!(state_label_as(Some(r"$\bar{n}$"), None, true).as_deref(), Some(r"$\bar{n}$"));
        // An explicit label with its own unit keeps it; one without gets the unit, raised.
        assert_eq!(quantity_label_as(Some("n"), Some("µm^-1"), "value", Some("Density (per µm)"), true), "Density (per µm)");
        assert_eq!(quantity_label_as(Some("n"), Some("µm^-1"), "value", Some("Density"), true), "Density (µm$^{-1}$)");
    }
}
