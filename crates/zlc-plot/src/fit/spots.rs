//! Gaussian spots on a regular image: the one image kernel.
//!
//! `N` spots share an offset `B` and their 1/e radii `R_x`, `R_y`; spot `k`
//! has its own amplitude `A_k` and centre `(x_k, y_k)`. A pixel reads the
//! spots averaged over its own area, as a camera pixel collects them:
//!
//! `f(i, j) = B + sum_k A_k X_k(i) Y_k(j)`, with
//! `X_k(i) = (1 / w_i) * integral over pixel i of exp(-(t - x_k)^2 / R_x^2) dt`
//!
//! and `Y_k` the same on y. Each spot is the product of one vector per axis,
//! so the objective, its gradient and its information are inner products of
//! those vectors and of the image with them.
//!
//! A model reads the kernel through its [`SpotLayout`]: which of its
//! parameters fills each slot of the kernel. `anisotropic_gaussian_center`
//! is one spot, slot for slot; `radial_gaussian_center` is the same spot
//! with `R_y` read from `R_x`'s parameter; a run's group of spots
//! (`spec::gaussian_spots`) is `N` of them. Fits seed on a bounded proxy and
//! refine on the full frame through the trust-region solver, with the
//! closed-form objective, its information and the deferred per-pixel arrays.

use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use super::blas;
use super::engine::{Check, CellOutcome, FitRequest};
use super::models::{point_terms, Axes, Likelihood, LOSS_LINEAR};
use super::num::{erfc, fsum, numpy_sum, pmax, sequential_sum, Zr, EPSILON};
pub use super::plane::Samples;
use super::plane::{centred_context, plane_products, residual_rss};
use super::prepare::{spot_moments, Seeds};
use super::result::{DeferredArrays, ErrorBasis, FitError, FitOptions, FitResult, ObservationArrays, SolveDiagnostics};
use super::scratch::Scratch;
use super::shared::{authored_seed, fixed_parameter_partition, solver_bounds, too_few_points, warm_seed};
use super::spec::FitModelSpec;
use super::trf::{self, CellObjective, STATUS_MAX_NFEV};

pub const STRIPE_ROWS: usize = 64;
pub const SAMPLE_LIMIT: usize = 129;
pub const IMAGE_FTOL: f64 = 1e-10;
pub const IMAGE_GTOL: f64 = 1e-8;
pub const PROXY_TOL: f64 = 1e-5;

/// `RegularImageFitInput`: a Cartesian image without coordinate grids,
/// its samples in the camera's own storage (u8/u16/i16/f32/f64). Each
/// coordinate is a pixel's centre; a pixel reaches halfway to its neighbours.
#[derive(Debug, Clone)]
pub struct RegularImageFitInput {
    pub x: Arc<[f64]>,
    pub y: Arc<[f64]>,
    /// Row-major `(len(y), len(x))`.
    pub observations: Samples,
    pub valid_mask: Option<Arc<[bool]>>,
    pub selected_indices: Option<Arc<[i64]>>,
}

impl RegularImageFitInput {
    pub fn new(x: Vec<f64>, y: Vec<f64>, observations: impl Into<Samples>, valid_mask: Option<Vec<bool>>, selected_indices: Option<Vec<i64>>) -> Result<Self, FitError> {
        let observations = observations.into();
        if x.is_empty() || y.is_empty() {
            return Err(FitError::value("regular image coordinates cannot be empty"));
        }
        if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err(FitError::value("regular image coordinates must be finite"));
        }
        for (name, values) in [("x", &x), ("y", &y)] {
            if values.len() > 1 {
                let increasing = values.windows(2).all(|w| w[1] - w[0] > 0.0);
                let decreasing = values.windows(2).all(|w| w[1] - w[0] < 0.0);
                if !(increasing || decreasing) {
                    return Err(FitError::value(format!("regular image {name} coordinates must be strictly monotonic")));
                }
            }
        }
        if observations.len() != x.len() * y.len() {
            return Err(FitError::value("regular image observations must have shape (len(y), len(x))"));
        }
        if let Some(mask) = &valid_mask {
            if mask.len() != observations.len() {
                return Err(FitError::value("regular image valid_mask must match observations"));
            }
        }
        if let Some(indices) = &selected_indices {
            if indices.len() != observations.len() {
                return Err(FitError::value("regular image selected_indices must identify every image cell"));
            }
        }
        Ok(RegularImageFitInput {
            x: x.into(),
            y: y.into(),
            observations,
            valid_mask: valid_mask.map(Into::into),
            selected_indices: selected_indices.map(Into::into),
        })
    }
    pub fn width(&self) -> usize { self.x.len() }
    pub fn height(&self) -> usize { self.y.len() }
}

// --------------------------------------------------------------------------
// The kernel
// --------------------------------------------------------------------------

/// Which model parameter fills each slot of the kernel:
/// `[B, R_x, R_y, A_0, x_0, y_0, A_1, x_1, y_1, ...]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpotLayout {
    source: Vec<usize>,
}

impl SpotLayout {
    /// `source[slot]`: the model parameter each slot reads; at least one spot.
    pub fn new(source: Vec<usize>) -> Self {
        assert!(source.len() >= 6 && source.len() % 3 == 0, "a spot layout is [B, R_x, R_y] and three slots per spot");
        SpotLayout { source }
    }
    /// `N` spots whose model lists the slots in order:
    /// `[offset, radius_x, radius_y, (amplitude_k, center_x_k, center_y_k) for each spot]`.
    pub fn in_order(spots: usize) -> Self { SpotLayout::new((0..3 + 3 * spots).collect()) }
    pub fn spots(&self) -> usize { self.source.len() / 3 - 1 }
    pub fn source(&self) -> &[usize] { &self.source }
    fn offset(&self) -> usize { self.source[0] }
    fn radius(&self, axis: usize) -> usize { self.source[1 + axis] }
    fn amplitude(&self, spot: usize) -> usize { self.source[3 + 3 * spot] }
    fn center(&self, spot: usize, axis: usize) -> usize { self.source[4 + 3 * spot + axis] }
    /// The parameters the image is linear in (the offset, then each amplitude), when no other slot
    /// reads them: what [`Projected`] solves out.
    fn linear(&self) -> Option<Vec<usize>> {
        let linear: Vec<usize> = std::iter::once(self.offset()).chain((0..self.spots()).map(|k| self.amplitude(k))).collect();
        let shared = |parameter: usize| self.source.iter().filter(|&&p| p == parameter).count() != 1;
        (!linear.iter().any(|&p| shared(p))).then_some(linear)
    }
}

/// `sqrt(pi) / 2`.
const HALF_SQRT_PI: f64 = 0.886_226_925_452_758;

/// The pixels along one axis: each sample's two edges, halfway to its
/// neighbours (the outer ones as far out as the inner ones are in).
#[derive(Debug, Clone)]
struct Pixels {
    low: Vec<f64>,
    high: Vec<f64>,
}

impl Pixels {
    /// `step`: a lone sample's width (the other axis's pitch; zero reads it at its centre).
    fn of(coordinates: &[f64], step: f64) -> Self {
        let n = coordinates.len();
        let mut low = Vec::with_capacity(n);
        let mut high = Vec::with_capacity(n);
        for i in 0..n {
            let c = coordinates[i];
            let before = if i > 0 { 0.5 * (coordinates[i - 1] + c) } else if n > 1 { c - 0.5 * (coordinates[1] - c) } else { c - 0.5 * step };
            let after = if i + 1 < n { 0.5 * (c + coordinates[i + 1]) } else if n > 1 { c + 0.5 * (c - coordinates[n - 2]) } else { c + 0.5 * step };
            low.push(before);
            high.push(after);
        }
        Pixels { low, high }
    }
    fn gather(&self, indices: &[usize]) -> Self { Pixels { low: indices.iter().map(|&i| self.low[i]).collect(), high: indices.iter().map(|&i| self.high[i]).collect() } }
    fn len(&self) -> usize { self.low.len() }
}

/// The finest pitch of a set of coordinates (`None` for a lone one).
fn pitch(coordinates: &[f64]) -> Option<f64> {
    coordinates.windows(2).map(|w| (w[1] - w[0]).abs()).reduce(f64::min)
}

/// The pixels of an image's two axes.
fn image_pixels(data: &RegularImageFitInput) -> [Pixels; 2] {
    let (x_pitch, y_pitch) = (pitch(&data.x), pitch(&data.y));
    [Pixels::of(&data.x, y_pitch.unwrap_or(0.0)), Pixels::of(&data.y, x_pitch.unwrap_or(0.0))]
}

/// `exp(-(t - centre)^2 / radius^2)` averaged over each pixel `[low, high]` of an axis, and that
/// average's derivative in the radius and in the centre; a pixel of no width reads its centre.
fn pixel_averages(pixels: &Pixels, centre: f64, radius: f64) -> [Vec<f64>; 3] {
    let mut terms = [Vec::with_capacity(pixels.len()), Vec::with_capacity(pixels.len()), Vec::with_capacity(pixels.len())];
    // The last pixel's upper edge, which the next one's lower edge usually is.
    let mut shared: Option<(f64, (f64, f64))> = None;
    for (&low, &high) in pixels.low.iter().zip(&pixels.high) {
        let (value, radius_term, centre_term) = if high == low {
            point_sample(low, centre, radius)
        } else {
            let (a, b) = ((low - centre) / radius, (high - centre) / radius);
            let lower = match shared { Some((edge, terms)) if edge == low => terms, _ => edge_terms(a) };
            let upper = edge_terms(b);
            shared = Some((high, upper));
            from_edges(a, b, lower, upper, high - low, radius)
        };
        terms[0].push(value);
        terms[1].push(radius_term);
        terms[2].push(centre_term);
    }
    terms
}

/// A pixel of no width: the Gaussian at its centre, and its derivatives.
#[inline]
fn point_sample(at: f64, centre: f64, radius: f64) -> (f64, f64, f64) {
    let delta = at - centre;
    let radius2 = radius * radius;
    let value = (-(delta * delta) / radius2).exp();
    (value, value * (2.0 * delta * delta / (radius2 * radius)), value * (2.0 * delta / radius2))
}

/// One pixel edge at `t` radii from the centre: `erfc(|t|)` and `exp(-t^2)` (a pixel's two edges
/// are its neighbours' too, so a row of pixels reads each once).
#[inline]
fn edge_terms(t: f64) -> (f64, f64) {
    (erfc(t.abs()), (-(t * t)).exp())
}

/// One pixel's [`pixel_averages`] from its edges `a < b` (in radii from the centre) and their [`edge_terms`].
#[inline]
fn from_edges(a: f64, b: f64, (ca, ea): (f64, f64), (cb, eb): (f64, f64), width: f64, radius: f64) -> (f64, f64, f64) {
    // `erf(b) - erf(a)`: a pixel in one tail reads the difference of two small complements, not of
    // two numbers near one; a pixel across the centre adds the two halves.
    let difference = if a >= 0.0 && b >= 0.0 {
        ca - cb
    } else if a <= 0.0 && b <= 0.0 {
        cb - ca
    } else {
        (1.0 - cb) + (1.0 - ca)
    };
    let value = radius * HALF_SQRT_PI / width * difference;
    (value, value / radius + (a * ea - b * eb) / width, (ea - eb) / width)
}

/// One parameter vector read through a layout: the offset, each amplitude, and each spot's three
/// vectors per axis -- its pixel averages, their derivative in the radius and in the centre --
/// then a vector of ones (index `3 N`).
struct Spots {
    offset: f64,
    amplitudes: Vec<f64>,
    x: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
}

impl Spots {
    /// `None` for a radius that is not positive.
    fn read(layout: &SpotLayout, pixels: [&Pixels; 2], parameters: &[f64]) -> Option<Spots> {
        let radius = [parameters[layout.radius(0)], parameters[layout.radius(1)]];
        if !(radius[0] > 0.0 && radius[1] > 0.0) {
            return None;
        }
        let n = layout.spots();
        let axis = |axis: usize| -> Vec<Vec<f64>> {
            let pixels = pixels[axis];
            let mut vectors = Vec::with_capacity(3 * n + 1);
            for k in 0..n {
                vectors.extend(pixel_averages(pixels, parameters[layout.center(k, axis)], radius[axis]));
            }
            vectors.push(vec![1.0; pixels.len()]);
            vectors
        };
        Some(Spots { offset: parameters[layout.offset()], amplitudes: (0..n).map(|k| parameters[layout.amplitude(k)]).collect(), x: axis(0), y: axis(1) })
    }
    fn ones(&self) -> usize { 3 * self.amplitudes.len() }
    /// Each spot's amplitude with its two pixel-average vectors.
    fn bases(&self) -> Vec<(f64, &[f64], &[f64])> { self.amplitudes.iter().enumerate().map(|(k, &a)| (a, self.x[3 * k].as_slice(), self.y[3 * k].as_slice())).collect() }
}

/// One term of a derivative plane: `scale * x[x] (outer) y[y]`.
#[derive(Debug, Clone, Copy)]
struct Term {
    scale: f64,
    x: usize,
    y: usize,
}

/// Each model parameter's derivative plane as a sum of separable terms (the layout's slots that
/// read it, added: a parameter two slots share moves both).
fn parameter_terms(layout: &SpotLayout, count: usize, amplitudes: &[f64]) -> Vec<Vec<Term>> {
    let n = amplitudes.len();
    let ones = 3 * n;
    let mut terms = vec![Vec::new(); count];
    terms[layout.offset()].push(Term { scale: 1.0, x: ones, y: ones });
    for axis in 0..2 {
        for (k, &amplitude) in amplitudes.iter().enumerate() {
            let (x, y) = if axis == 0 { (3 * k + 1, 3 * k) } else { (3 * k, 3 * k + 1) };
            terms[layout.radius(axis)].push(Term { scale: amplitude, x, y });
        }
    }
    for (k, &amplitude) in amplitudes.iter().enumerate() {
        terms[layout.amplitude(k)].push(Term { scale: 1.0, x: 3 * k, y: 3 * k });
        terms[layout.center(k, 0)].push(Term { scale: amplitude, x: 3 * k + 2, y: 3 * k });
        terms[layout.center(k, 1)].push(Term { scale: amplitude, x: 3 * k, y: 3 * k + 2 });
    }
    terms
}

/// The inner products of every pair of one axis's vectors (row-major, symmetric).
fn gram(vectors: &[Vec<f64>]) -> Vec<f64> {
    let v = vectors.len();
    let mut out = vec![0.0; v * v];
    for left in 0..v {
        for right in left..v {
            let mut dot = 0.0;
            for (a, b) in vectors[left].iter().zip(&vectors[right]) {
                dot += a * b;
            }
            out[left * v + right] = dot;
            out[right * v + left] = dot;
        }
    }
    out
}

/// `A x = b` for a small symmetric positive-definite `A` (`n x n`, row-major) and `b` of `columns`
/// columns (`n x columns`, row-major, overwritten); `false` when `A` is not positive definite.
fn solve_positive(matrix: &[f64], n: usize, b: &mut [f64], columns: usize) -> bool {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum > 0.0 && sum.is_finite()) {
                    return false;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    for c in 0..columns {
        for i in 0..n {
            let mut sum = b[i * columns + c];
            for k in 0..i {
                sum -= l[i * n + k] * b[k * columns + c];
            }
            b[i * columns + c] = sum / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = b[i * columns + c];
            for k in i + 1..n {
                sum -= l[k * n + i] * b[k * columns + c];
            }
            b[i * columns + c] = sum / l[i * n + i];
        }
    }
    b.iter().all(|value| value.is_finite())
}

/// The closed-form objective of every valid pixel under plain least squares: the RSS, and with
/// `derivatives` the free gradient and Gauss-Newton information, from inner products of the
/// axis vectors and of the image with them. `context` (the refinement): the plane centred on its
/// first sample, `[reference, sum, sum of squares, count]`.
#[allow(clippy::too_many_arguments)]
fn linear_objective(
    layout: &SpotLayout,
    plane: Option<(&Plane, &Memo)>,
    parameters: &[f64],
    spots: &Spots,
    free_indices: &[usize],
    gradient: &mut [f64],
    information: &mut [f64],
    derivatives: bool,
    context: Option<&[f64; 4]>,
    observed_total: &dyn Fn() -> f64,
    information_only: bool,
) -> (f64, f64, bool) {
    let n = spots.amplitudes.len();
    let ones = spots.ones();
    let (width, height) = (spots.x[ones].len(), spots.y[ones].len());
    let offset = spots.offset - context.map_or(0.0, |c| c[0]);
    // `image @ x` for each spot's vectors (index `3 k + j`), as the call needs them.
    let mut products: Vec<Option<Vec<f64>>> = vec![None; 3 * n];
    let mut raw_rss = 0.0;
    let points = plane.map_or(0, |(p, _)| p.samples.len());
    if let (false, Some((plane, memo))) = (information_only, plane) {
        let key: Vec<u64> = parameters.iter().map(|v| v.to_bits()).collect();
        let (known, known_rss) = memo.recall(&key);
        if derivatives || context.is_some() {
            // One read of the plane for every vector the call needs; the
            // trial a derivative call repeats already gave the bases'.
            if let Some(known) = known {
                for (k, product) in known.into_iter().enumerate() {
                    products[3 * k] = Some(product);
                }
            }
            let wanted: Vec<usize> = (0..3 * n).filter(|&v| products[v].is_none() && (derivatives || v % 3 == 0)).collect();
            if !wanted.is_empty() {
                let vectors: Vec<&[f64]> = wanted.iter().map(|&v| spots.x[v].as_slice()).collect();
                for (&v, product) in wanted.iter().zip(plane_products(plane.samples, plane.reference, width, height, &vectors)) {
                    products[v] = Some(product);
                }
            }
        }
        if let Some(context) = context {
            let sums: Vec<(f64, f64)> = (0..n).map(|k| (sequential_sum(&spots.x[3 * k]), sequential_sum(&spots.y[3 * k]))).collect();
            let mut terms = Vec::with_capacity(n * n + 2 * n + 3);
            for k in 0..n {
                for l in 0..n {
                    terms.push(spots.amplitudes[k] * spots.amplitudes[l] * blas::ddot(&spots.x[3 * k], &spots.x[3 * l]) * blas::ddot(&spots.y[3 * k], &spots.y[3 * l]));
                }
            }
            for k in 0..n {
                terms.push(2.0 * spots.amplitudes[k] * offset * sums[k].0 * sums[k].1);
            }
            terms.push(offset * offset * points as f64);
            for k in 0..n {
                terms.push(-2.0 * spots.amplitudes[k] * blas::ddot(&spots.y[3 * k], products[3 * k].as_ref().expect("basis product")));
            }
            terms.push(-2.0 * offset * context[1]);
            terms.push(context[2]);
            let mut correction = 0.0;
            let mut magnitude = 0.0;
            for &term in &terms {
                let combined = raw_rss + term;
                correction += if f64::abs(raw_rss) >= term.abs() { (raw_rss - combined) + term } else { (term - combined) + raw_rss };
                raw_rss = combined;
                magnitude += term.abs();
            }
            raw_rss += correction;
            let operations = (n * (points + width + height) + 16) as f64;
            let mut roundoff = operations * EPSILON;
            roundoff /= 1.0 - roundoff;
            if raw_rss <= roundoff * magnitude {
                raw_rss = residual_rss(plane.samples, plane.reference, offset, &spots.bases());
            }
        } else {
            raw_rss = known_rss.unwrap_or_else(|| residual_rss(plane.samples, plane.reference, offset, &spots.bases()));
        }
        let bases = (derivatives || context.is_some()).then(|| (0..n).map(|k| products[3 * k].clone().expect("basis product")).collect());
        memo.remember(key, bases, context.is_none().then_some(raw_rss));
    }
    if !derivatives {
        return (0.5 * raw_rss, raw_rss, raw_rss.is_finite());
    }
    let v = ones + 1;
    let x_inner = gram(&spots.x);
    let y_inner = gram(&spots.y);
    let observed_sum = match context {
        Some(c) => c[1],
        None => observed_total(),
    };
    // `<image, x outer y>`: a spot's product, or the plane's sum.
    let data = |x: usize, y: usize| -> f64 {
        match &products.get(x).and_then(Option::as_ref) {
            Some(product) => {
                let mut dot = 0.0;
                for (a, b) in spots.y[y].iter().zip(product.iter()) {
                    dot += a * b;
                }
                dot
            }
            None if x == ones && y == ones => observed_sum,
            None => 0.0,
        }
    };
    // `<model, x outer y>`: the offset's plane and each spot's.
    let model = |x: usize, y: usize| -> f64 {
        let mut value = offset * x_inner[ones * v + x] * y_inner[ones * v + y];
        for (k, &amplitude) in spots.amplitudes.iter().enumerate() {
            value += amplitude * x_inner[3 * k * v + x] * y_inner[3 * k * v + y];
        }
        value
    };
    let count = parameters.len();
    let terms = parameter_terms(layout, count, &spots.amplitudes);
    let mut full_gradient = vec![0.0; count];
    let mut full_information = vec![0.0; count * count];
    for parameter in 0..count {
        let mut value = 0.0;
        for term in &terms[parameter] {
            value += term.scale * (model(term.x, term.y) - data(term.x, term.y));
        }
        full_gradient[parameter] = value;
        for other in 0..=parameter {
            let mut value = 0.0;
            for left in &terms[parameter] {
                for right in &terms[other] {
                    value += left.scale * right.scale * y_inner[left.y * v + right.y] * x_inner[left.x * v + right.x];
                }
            }
            full_information[parameter * count + other] = value;
            full_information[other * count + parameter] = value;
        }
    }
    let n_free = free_indices.len();
    for row in 0..n_free {
        gradient[row] = full_gradient[free_indices[row]];
        for column in 0..n_free {
            information[row * n_free + column] = full_information[free_indices[row] * count + free_indices[column]];
        }
    }
    let finite = raw_rss.is_finite() && gradient[..n_free].iter().all(|v| v.is_finite()) && information[..n_free * n_free].iter().all(|v| v.is_finite());
    (0.5 * raw_rss, raw_rss, finite)
}

/// The last evaluation's plane-wide results, by its parameters (bit for
/// bit): a solve's derivative call repeats the trial it accepted, whose
/// `image @ x` of each spot (and, on the proxy, residual RSS) are the same numbers.
#[derive(Default)]
#[allow(clippy::type_complexity)]
struct Memo(Mutex<Option<(Vec<u64>, Option<Vec<Vec<f64>>>, Option<f64>)>>);

impl Memo {
    fn recall(&self, key: &[u64]) -> (Option<Vec<Vec<f64>>>, Option<f64>) {
        match &*self.0.lock().expect("memo") {
            Some((known, products, rss)) if known == key => (products.clone(), *rss),
            _ => (None, None),
        }
    }
    fn remember(&self, key: Vec<u64>, products: Option<Vec<Vec<f64>>>, rss: Option<f64>) { *self.0.lock().expect("memo") = Some((key, products, rss)); }
}

/// A plane as an objective reads it: each sample less `reference` (the
/// refinement's centring; zero on the proxy).
struct Plane<'a> {
    samples: &'a Samples,
    reference: f64,
}

/// The grid-layout objective of one cell.
struct GridObjective<'a> {
    layout: &'a SpotLayout,
    pixels: [&'a Pixels; 2],
    plane: Plane<'a>,
    /// `None`: every sample valid.
    valid: Option<&'a [bool]>,
    context: Option<[f64; 4]>,
    loss_code: i64,
    selected: usize,
    observed_sum: OnceLock<f64>,
    memo: Memo,
    /// The bounded proxy stage (it only seeds the refinement).
    proxy: bool,
}

impl CellObjective for GridObjective<'_> {
    fn evaluate(&self, parameters: &[f64], free_indices: &[usize], gradient: &mut [f64], information: &mut [f64], jacobian_row: &mut [f64], derivatives: bool) -> Zr<(f64, f64, bool)> {
        let point_count = self.plane.samples.len();
        if point_count == 0 || self.pixels[0].len() * self.pixels[1].len() != point_count {
            return Ok((f64::INFINITY, f64::INFINITY, false));
        }
        let Some(spots) = Spots::read(self.layout, self.pixels, parameters) else {
            return Ok((f64::INFINITY, f64::INFINITY, false));
        };
        if self.closed_form() {
            let observed_total = || self.observed_total();
            return Ok(linear_objective(self.layout, Some((&self.plane, &self.memo)), parameters, &spots, free_indices, gradient, information, derivatives, self.context.as_ref(), &observed_total, false));
        }
        let terms = parameter_terms(self.layout, parameters.len(), &spots.amplitudes);
        let offset = spots.offset - self.context.map_or(0.0, |c| c[0]);
        let pass = GeneralPass { reference: self.plane.reference, valid: self.valid, spots: &spots, offset, terms: &terms, loss_code: self.loss_code, free: free_indices, derivatives };
        let plain = self.loss_code == LOSS_LINEAR;
        macro_rules! run {
            ($s:expr) => {
                if plain { pass.run::<true, _>($s, gradient, information, jacobian_row) } else { pass.run::<false, _>($s, gradient, information, jacobian_row) }
            };
        }
        match self.plane.samples {
            Samples::U8(s) => run!(s),
            Samples::U16(s) => run!(s),
            Samples::I16(s) => run!(s),
            Samples::F32(s) => run!(s),
            Samples::F64(s) => run!(s),
        }
    }
    fn selected(&self) -> usize { self.selected }
    /// A stalled solve on a frame of many small spots (a single Gaussian
    /// drawn onto one atom of an array). On the bounded proxy the spot is
    /// narrower than the proxy's sample spacing, so the solve creeps toward
    /// the radius floor for thousands of iterations without moving its
    /// centre: the proxy only seeds the refinement, which takes the point it
    /// has reached. The full-resolution refinement crawls along the valley
    /// where amplitude and radius trade off (often to the evaluation budget):
    /// it goes on with the offset and amplitudes solved out ([`Projected`]),
    /// which has no such valley and reaches the same minimum.
    fn finish_stalled(&self, params: &[f64], free: &[usize], values: &[f64], cost: f64, raw_rss: f64, lower: &[f64], upper: &[f64],
                      budget: i64, (ftol, xtol, gtol): (f64, f64, f64)) -> Option<Result<trf::SeedOutcome, trf::SolveError>> {
        if self.proxy {
            return Some(Ok(trf::SeedOutcome { values: values.to_vec(), cost, raw_rss, status: trf::STATUS_FTOL, iterations: 0, nfev: 0, njev: 0 }));
        }
        let count = params.len();
        if !self.closed_form() || free.len() != count || free.iter().enumerate().any(|(index, &parameter)| index != parameter) {
            return None;
        }
        let linear = self.layout.linear()?;
        let shape: Vec<usize> = (0..count).filter(|p| !linear.contains(p)).collect();
        let projected = Projected {
            grid: self,
            lower: linear.iter().map(|&p| lower[p]).collect(),
            upper: linear.iter().map(|&p| upper[p]).collect(),
            linear,
            product: Mutex::default(),
        };
        let pick = |from: &[f64]| shape.iter().map(|&p| from[p]).collect::<Vec<f64>>();
        let outcome = match trf::solve_seed(&projected, params, &shape, &pick(values), &pick(lower), &pick(upper), budget, ftol, xtol, gtol) {
            Ok(outcome) => outcome,
            Err(error) => return Some(Err(error)),
        };
        if outcome.status == trf::STATUS_INVALID {
            return None;
        }
        let mut answer = params.to_vec();
        for (&p, &value) in shape.iter().zip(&outcome.values) {
            answer[p] = value;
        }
        let Some(solved) = projected.solve(&answer) else { return None };
        for (&p, &value) in projected.linear.iter().zip(&solved.values) {
            answer[p] = value;
        }
        Some(Ok(trf::SeedOutcome { values: answer, ..outcome }))
    }
}

impl GridObjective<'_> {
    /// Every sample valid under plain least squares: the closed-form objective.
    fn closed_form(&self) -> bool {
        let all_valid = match &self.context {
            Some(c) => c[3] == self.plane.samples.len() as f64,
            None => self.valid.is_none_or(|valid| valid.iter().all(|&v| v)),
        };
        all_valid && self.loss_code == LOSS_LINEAR
    }

    /// The observed (reference-less) sum, the same every call: summed once.
    fn observed_total(&self) -> f64 {
        *self.observed_sum.get_or_init(|| {
            let mut total = 0.0;
            for p in 0..self.plane.samples.len() {
                total += self.plane.samples.get(p) - self.plane.reference;
            }
            total
        })
    }
}

/// A shape's exact least-squares offset and amplitudes, with what gave them.
struct Solved {
    /// In [`Projected::linear`]'s order.
    values: Vec<f64>,
    spots: Spots,
    products: Vec<Vec<f64>>,
}

/// The closed-form image objective with its linear parameters solved out
/// (variable projection): for each shape (radii, centres) the offset and
/// amplitudes are the least-squares ones, the cost is the full objective's
/// there, and the solver walks the shape alone on the Schur complement of the
/// information on the linear parameters (Kaufman's step). Its minima are the
/// full objective's.
struct Projected<'a, 'b> {
    grid: &'a GridObjective<'b>,
    /// The model parameters solved out: the offset, then each amplitude.
    linear: Vec<usize>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// The last shape's `image @ x` of each spot (a derivative call repeats the trial it accepted).
    #[allow(clippy::type_complexity)]
    product: Mutex<Option<(Vec<u64>, Vec<Vec<f64>>)>>,
}

impl Projected<'_, '_> {
    /// `None` where the normal equations are singular or the answer is out of bounds.
    fn solve(&self, parameters: &[f64]) -> Option<Solved> {
        let grid = self.grid;
        let spots = Spots::read(grid.layout, grid.pixels, parameters)?;
        let n = spots.amplitudes.len();
        let key: Vec<u64> = parameters.iter().enumerate().filter(|(p, _)| !self.linear.contains(p)).map(|(_, value)| value.to_bits()).collect();
        let known = match &*self.product.lock().expect("product") {
            Some((shape, products)) if *shape == key => Some(products.clone()),
            _ => None,
        };
        let products = match known {
            Some(products) => products,
            None => {
                let bases: Vec<&[f64]> = (0..n).map(|k| spots.x[3 * k].as_slice()).collect();
                let products = plane_products(grid.plane.samples, grid.plane.reference, grid.pixels[0].len(), grid.pixels[1].len(), &bases);
                *self.product.lock().expect("product") = Some((key, products.clone()));
                products
            }
        };
        let m = n + 1;
        let mut normal = vec![0.0; m * m];
        let mut right = vec![0.0; m];
        normal[0] = grid.plane.samples.len() as f64;
        right[0] = grid.context.map_or_else(|| grid.observed_total(), |c| c[1]);
        for k in 0..n {
            let sum = sequential_sum(&spots.x[3 * k]) * sequential_sum(&spots.y[3 * k]);
            normal[1 + k] = sum;
            normal[(1 + k) * m] = sum;
            for l in 0..=k {
                let value = blas::ddot(&spots.x[3 * k], &spots.x[3 * l]) * blas::ddot(&spots.y[3 * k], &spots.y[3 * l]);
                normal[(1 + k) * m + 1 + l] = value;
                normal[(1 + l) * m + 1 + k] = value;
            }
            right[1 + k] = blas::ddot(&spots.y[3 * k], &products[k]);
        }
        if !solve_positive(&normal, m, &mut right, 1) {
            return None;
        }
        right[0] += grid.context.map_or(0.0, |c| c[0]);
        let inside = right.iter().enumerate().all(|(index, &value)| value.is_finite() && value >= self.lower[index] && value <= self.upper[index]);
        inside.then_some(Solved { values: right, spots, products })
    }
}

impl CellObjective for Projected<'_, '_> {
    fn evaluate(&self, parameters: &[f64], free_indices: &[usize], gradient: &mut [f64], information: &mut [f64], _jacobian_row: &mut [f64], derivatives: bool) -> Zr<(f64, f64, bool)> {
        let Some(solved) = self.solve(parameters) else { return Ok((f64::INFINITY, f64::INFINITY, false)) };
        let grid = self.grid;
        let mut full = parameters.to_vec();
        for (&p, &value) in self.linear.iter().zip(&solved.values) {
            full[p] = value;
        }
        let spots = Spots { offset: full[grid.layout.offset()], amplitudes: (0..solved.spots.amplitudes.len()).map(|k| full[grid.layout.amplitude(k)]).collect(), ..solved.spots };
        let count = full.len();
        grid.memo.remember(full.iter().map(|value| value.to_bits()).collect(), Some(solved.products), None);
        let every: Vec<usize> = (0..count).collect();
        let mut full_gradient = vec![0.0; count];
        let mut full_information = vec![0.0; count * count];
        let observed_total = || grid.observed_total();
        let (cost, raw_rss, finite) = linear_objective(grid.layout, Some((&grid.plane, &grid.memo)), &full, &spots, &every, &mut full_gradient, &mut full_information,
                                                       derivatives, grid.context.as_ref(), &observed_total, false);
        if !derivatives || !finite {
            return Ok((cost, raw_rss, finite));
        }
        // The shape's information less what the linear parameters explain.
        let m = self.linear.len();
        let n = free_indices.len();
        let entry = |row: usize, column: usize| full_information[row * count + column];
        let mut block = vec![0.0; m * m];
        let mut explained = vec![0.0; m * n];
        for (a, &p) in self.linear.iter().enumerate() {
            for (b, &q) in self.linear.iter().enumerate() {
                block[a * m + b] = entry(p, q);
            }
            for (c, &q) in free_indices.iter().enumerate() {
                explained[a * n + c] = entry(p, q);
            }
        }
        let cross = explained.clone();
        if !solve_positive(&block, m, &mut explained, n) {
            return Ok((cost, raw_rss, false));
        }
        for (row, &p) in free_indices.iter().enumerate() {
            gradient[row] = full_gradient[p];
            for column in 0..n {
                let mut value = entry(p, free_indices[column]);
                for a in 0..m {
                    value -= cross[a * n + row] * explained[a * n + column];
                }
                information[row * n + column] = value;
            }
        }
        let finite = gradient[..n].iter().chain(&information[..n * n]).all(|value| value.is_finite());
        Ok((cost, raw_rss, finite))
    }
    fn selected(&self) -> usize { self.grid.selected }
}

/// The point-by-point objective (off the closed form: masks, non-finite
/// samples, robust losses): every valid pixel in row-major order into one
/// cost, one RSS and, with derivatives, the free gradient and information.
struct GeneralPass<'a> {
    reference: f64,
    valid: Option<&'a [bool]>,
    spots: &'a Spots,
    /// Less the reference.
    offset: f64,
    terms: &'a [Vec<Term>],
    loss_code: i64,
    free: &'a [usize],
    derivatives: bool,
}

impl GeneralPass<'_> {
    /// `PLAIN`: linear loss.
    fn run<const PLAIN: bool, T: super::plane::Sample>(&self, s: &[T], gradient: &mut [f64], information: &mut [f64], jacobian_row: &mut [f64]) -> Zr<(f64, f64, bool)> {
        let spots = self.spots;
        let ones = spots.ones();
        let (width, height) = (spots.x[ones].len(), spots.y[ones].len());
        let nfree = self.free.len();
        let mut g = vec![0.0_f64; nfree];
        let mut info = vec![0.0_f64; nfree * nfree];
        let mut projected = vec![0.0_f64; nfree];
        let mut cost = 0.0;
        let mut raw_rss = 0.0;
        for row in 0..height {
            for column in 0..width {
                let point = row * width + column;
                if self.valid.is_some_and(|valid| !valid[point]) {
                    continue;
                }
                let mut shape = 0.0;
                for (k, &amplitude) in spots.amplitudes.iter().enumerate() {
                    shape += amplitude * (spots.y[3 * k][row] * spots.x[3 * k][column]);
                }
                let predicted = shape + self.offset;
                let observed = s[point].value() - self.reference;
                let (_raw, squared, local_cost, gradient_factor, information_factor, finite) =
                    if PLAIN { point_terms(predicted, observed, Likelihood::Gaussian, f64::NAN, 1.0, false, LOSS_LINEAR)? } else { point_terms(predicted, observed, Likelihood::Gaussian, f64::NAN, 1.0, false, self.loss_code)? };
                if !finite || !predicted.is_finite() {
                    return Ok((f64::INFINITY, f64::INFINITY, false));
                }
                cost += local_cost;
                raw_rss += squared;
                if !self.derivatives {
                    continue;
                }
                for (slot, &parameter) in projected.iter_mut().zip(self.free) {
                    let mut value = 0.0;
                    for term in &self.terms[parameter] {
                        value += term.scale * (spots.y[term.y][row] * spots.x[term.x][column]);
                    }
                    if !value.is_finite() {
                        return Ok((f64::INFINITY, f64::INFINITY, false));
                    }
                    *slot = value;
                }
                for r in 0..nfree {
                    let value = projected[r];
                    g[r] += value * gradient_factor;
                    for c in 0..=r {
                        info[r * nfree + c] += value * projected[c] * information_factor;
                    }
                }
            }
        }
        if self.derivatives {
            jacobian_row[..nfree].copy_from_slice(&projected);
            for r in 0..nfree {
                gradient[r] = g[r];
                for c in 0..=r {
                    information[r * nfree + c] = info[r * nfree + c];
                    information[c * nfree + r] = info[r * nfree + c];
                }
            }
        }
        Ok((cost, raw_rss, cost.is_finite() && raw_rss.is_finite()))
    }
}

/// The information of every parameter and the direct RSS of one cell at its solution (centred
/// parameters and plane).
fn information_and_rss(layout: &SpotLayout, pixels: [&Pixels; 2], parameters: &[f64], plane: &Plane) -> (Vec<f64>, f64) {
    let count = parameters.len();
    let nan = (vec![f64::NAN; count * count], f64::NAN);
    if parameters.iter().any(|v| !v.is_finite()) {
        return nan;
    }
    let Some(spots) = Spots::read(layout, pixels, parameters) else { return nan };
    let free: Vec<usize> = (0..count).collect();
    let mut gradient = vec![0.0; count];
    let mut information = vec![0.0; count * count];
    linear_objective(layout, None, parameters, &spots, &free, &mut gradient, &mut information, true, None, &|| 0.0, true);
    // Stripe by stripe, each from a total of zero: one residual pass.
    (information, residual_rss(plane.samples, plane.reference, spots.offset, &spots.bases()))
}

// --------------------------------------------------------------------------
// Preparation
// --------------------------------------------------------------------------

struct CroppedImage {
    data: RegularImageFitInput,
    origin: Option<(usize, usize, usize)>,
}

fn row_has(mask: &[bool], width: usize, row: usize) -> bool { mask[row * width..(row + 1) * width].iter().any(|&v| v) }

/// `np.any(mask, axis=0)`: the rows OR-ed together in one row-major pass.
fn columns_have(mask: &[bool], width: usize) -> Vec<bool> {
    let mut any = vec![false; width];
    for row in mask.chunks_exact(width.max(1)) {
        for (flag, &value) in any.iter_mut().zip(row) {
            *flag |= value;
        }
    }
    any
}

/// `_crop_to_valid_bounds`.
fn crop_to_valid_bounds(data: &RegularImageFitInput, check: &Check) -> Result<CroppedImage, FitError> {
    let Some(mask) = &data.valid_mask else { return Ok(CroppedImage { data: data.clone(), origin: None }) };
    check.check()?;
    let (height, width) = (data.height(), data.width());
    let rows: Vec<usize> = (0..height).filter(|&r| row_has(mask, width, r)).collect();
    let columns: Vec<usize> = columns_have(mask, width).iter().enumerate().filter(|(_, any)| **any).map(|(c, _)| c).collect();
    if rows.is_empty() || columns.is_empty() {
        return Err(FitError::value("regular image has no finite valid observations"));
    }
    let (y0, y1) = (rows[0], rows[rows.len() - 1] + 1);
    let (x0, x1) = (columns[0], columns[columns.len() - 1] + 1);
    let cropped_mask: Vec<bool> = (y0..y1).flat_map(|r| (x0..x1).map(move |c| (r, c))).map(|(r, c)| mask[r * width + c]).collect();
    let all_valid = cropped_mask.iter().all(|&v| v);
    if (y1 - y0, x1 - x0) == (height, width) {
        if !all_valid {
            return Ok(CroppedImage { data: data.clone(), origin: None });
        }
        let mut full = data.clone();
        full.valid_mask = None;
        return Ok(CroppedImage { data: full, origin: None });
    }
    let observations = data.observations.gather((y0..y1).flat_map(|r| (x0..x1).map(move |c| r * width + c)));
    let selected: Option<Vec<i64>> = data.selected_indices.as_ref().map(|s| (y0..y1).flat_map(|r| (x0..x1).map(move |c| (r, c))).map(|(r, c)| s[r * width + c]).collect());
    let origin = if selected.is_some() { None } else { Some((y0, x0, width)) };
    let cropped = RegularImageFitInput::new(data.x[x0..x1].to_vec(), data.y[y0..y1].to_vec(), observations, if all_valid { None } else { Some(cropped_mask) }, selected)?;
    Ok(CroppedImage { data: cropped, origin })
}

/// `np.linspace(0, n - 1, count, dtype=np.int64)` positions.
fn linspace_indices(n: usize, count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0];
    }
    let div = (count - 1) as f64;
    let stop = (n - 1) as f64;
    let step = stop / div;
    let mut out: Vec<usize> = (0..count)
        .map(|i| {
            let value = if step == 0.0 { (i as f64 / div) * stop } else { i as f64 * step };
            value.floor() as usize
        })
        .collect();
    out[count - 1] = n - 1;
    out
}

fn bounded_indices(valid: &[bool], limit: usize) -> Vec<usize> {
    let indices: Vec<usize> = (0..valid.len()).filter(|&i| valid[i]).collect();
    let count = indices.len().min(limit);
    if indices.is_empty() {
        return Vec::new();
    }
    linspace_indices(indices.len(), count).into_iter().map(|p| indices[p]).collect()
}

/// The bounded proxy and the pixels its samples are (each a pixel of the full image).
fn subsample(data: &RegularImageFitInput, pixels: &[Pixels; 2], limit: usize, check: &Check) -> Result<(RegularImageFitInput, [Pixels; 2]), FitError> {
    let (height, width) = (data.height(), data.width());
    if height <= limit && width <= limit {
        return Ok((data.clone(), pixels.clone()));
    }
    check.check()?;
    let mut mask: Option<Scratch<bool>> = data.valid_mask.as_ref().map(|m| Scratch::copied(m));
    if data.observations.is_float() {
        let finite = Scratch::collected(data.observations.len(), (0..data.observations.len()).map(|p| data.observations.get(p).is_finite()));
        mask = Some(match mask {
            None => finite,
            Some(m) => Scratch::collected(m.len(), m.iter().zip(finite.iter()).map(|(a, b)| *a && *b)),
        });
    }
    let (y_index, x_index) = match &mask {
        None => (bounded_indices(&vec![true; height], limit), bounded_indices(&vec![true; width], limit)),
        Some(m) => (
            bounded_indices(&(0..height).map(|r| row_has(m, width, r)).collect::<Vec<bool>>(), limit),
            bounded_indices(&columns_have(m, width), limit),
        ),
    };
    if y_index.is_empty() || x_index.is_empty() {
        return Err(FitError::value("regular image has no finite valid observations"));
    }
    let observations: Vec<f64> = y_index.iter().flat_map(|&r| x_index.iter().map(move |&c| (r, c))).map(|(r, c)| data.observations.get(r * width + c)).collect();
    let mut valid: Vec<bool> = observations.iter().map(|v| v.is_finite()).collect();
    if let Some(m) = &data.valid_mask {
        for (k, (r, c)) in y_index.iter().flat_map(|&r| x_index.iter().map(move |&c| (r, c))).enumerate() {
            valid[k] = valid[k] && m[r * width + c];
        }
    }
    let all = valid.iter().all(|&v| v);
    let proxy = RegularImageFitInput::new(x_index.iter().map(|&c| data.x[c]).collect(), y_index.iter().map(|&r| data.y[r]).collect(), observations, if all { None } else { Some(valid) }, None)?;
    Ok((proxy, [pixels[0].gather(&x_index), pixels[1].gather(&y_index)]))
}

/// The deferred per-pixel arrays: each valid pixel's fitted value, residual and index.
fn result_arrays(layout: &SpotLayout, pixels: &[Pixels; 2], data: &RegularImageFitInput, parameters: &[f64], count: usize, origin: Option<(usize, usize, usize)>) -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let mut fitted = Vec::with_capacity(count);
    let mut residuals = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(count);
    let Some(spots) = Spots::read(layout, [&pixels[0], &pixels[1]], parameters) else { return (fitted, residuals, indices) };
    let width = data.width();
    let finite_everywhere = !data.observations.is_float() || (0..data.observations.len()).all(|p| data.observations.get(p).is_finite());
    for row in 0..data.height() {
        for column in 0..width {
            let point = row * width + column;
            let masked_out = data.valid_mask.as_ref().is_some_and(|m| !m[point]) || (!finite_everywhere && !data.observations.get(point).is_finite());
            if masked_out {
                continue;
            }
            let mut predicted = 0.0;
            for (k, &amplitude) in spots.amplitudes.iter().enumerate() {
                predicted += amplitude * spots.y[3 * k][row] * spots.x[3 * k][column];
            }
            predicted += spots.offset;
            fitted.push(predicted);
            residuals.push(data.observations.get(point) - predicted);
            indices.push(match (&data.selected_indices, origin) {
                (Some(s), _) => s[point],
                (None, None) => point as i64,
                (None, Some((row_origin, column_origin, full_width))) => ((row + row_origin) * full_width + column_origin + column) as i64,
            });
        }
    }
    (fitted, residuals, indices)
}

/// One stripe's share of the striped objective.
struct StripeShare {
    cost: f64,
    square_sum: f64,
    information: Vec<f64>,
    count: usize,
}

/// The masked or robust final pass: `(cost, rss, information, observation count)`. Each stripe's
/// share is its own (stripes in parallel, each checked first), added in stripe order.
fn striped_objective(layout: &SpotLayout, pixels: &[Pixels; 2], data: &RegularImageFitInput, parameters: &[f64], loss: &str, check: &Check) -> Result<(f64, f64, Vec<f64>, usize), FitError> {
    let p = parameters.len();
    let spots = Spots::read(layout, [&pixels[0], &pixels[1]], parameters).ok_or_else(|| FitError::FloatingPoint("regular-image objective is non-finite".into()))?;
    let terms = parameter_terms(layout, p, &spots.amplitudes);
    let width = data.width();
    let samples = &data.observations;
    let finite_everywhere = !samples.is_float() || (0..samples.len()).all(|p| samples.get(p).is_finite());
    let stripe = |start: usize| -> Result<StripeShare, FitError> {
        check.check()?;
        let stop = data.height().min(start + STRIPE_ROWS);
        let selected: Vec<usize> = (start * width..stop * width)
            .filter(|&point| !(data.valid_mask.as_ref().is_some_and(|mask| !mask[point]) || (!finite_everywhere && !samples.get(point).is_finite())))
            .collect();
        let rows = selected.len();
        let mut residual = Vec::with_capacity(rows);
        let mut jacobian = vec![0.0; rows * p];
        for (i, &point) in selected.iter().enumerate() {
            let (row, column) = (point / width, point % width);
            let mut predicted = 0.0;
            for (k, &amplitude) in spots.amplitudes.iter().enumerate() {
                predicted += amplitude * (spots.y[3 * k][row] * spots.x[3 * k][column]);
            }
            residual.push(predicted + spots.offset - samples.get(point));
            for (parameter, parameter_terms) in terms.iter().enumerate() {
                let mut value = 0.0;
                for term in parameter_terms {
                    value += term.scale * (spots.y[term.y][row] * spots.x[term.x][column]);
                }
                jacobian[i * p + parameter] = value;
            }
        }
        let (rho, _first, weight) = loss_terms(&residual, loss);
        let mut weighted_jacobian = jacobian.clone();
        for i in 0..rows {
            for value in &mut weighted_jacobian[i * p..(i + 1) * p] {
                *value *= weight[i];
            }
        }
        Ok(StripeShare { cost: 0.5 * numpy_sum(&rho), square_sum: blas::ddot(&residual, &residual), information: blas::gemm_at_b(rows, p, p, &jacobian, &weighted_jacobian), count: rows })
    };
    let starts: Vec<usize> = (0..data.height()).step_by(STRIPE_ROWS).collect();
    let shares: Vec<StripeShare> = starts.par_iter().map(|&start| stripe(start)).collect::<Result<_, _>>()?;
    let mut information = vec![0.0; p * p];
    let mut observation_count = 0usize;
    for share in &shares {
        observation_count += share.count;
        for (total, value) in information.iter_mut().zip(&share.information) {
            *total += value;
        }
    }
    let cost = fsum(&shares.iter().map(|share| share.cost).collect::<Vec<f64>>());
    let rss = fsum(&shares.iter().map(|share| share.square_sum).collect::<Vec<f64>>());
    let finite = cost.is_finite() && rss.is_finite() && information.iter().all(|v| v.is_finite());
    if !finite {
        return Err(FitError::FloatingPoint("regular-image objective is non-finite".into()));
    }
    Ok((cost, rss, information, observation_count))
}

/// `_regular_image_loss_terms`.
fn loss_terms(residual: &[f64], loss: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let squared: Vec<f64> = residual.iter().map(|r| r * r).collect();
    if loss == "linear" {
        return (squared.clone(), vec![1.0; residual.len()], vec![1.0; residual.len()]);
    }
    let mut rho = Vec::with_capacity(residual.len());
    let mut first = Vec::with_capacity(residual.len());
    let mut second = Vec::with_capacity(residual.len());
    for &s in &squared {
        match loss {
            "soft_l1" => {
                let root = (1.0 + s).sqrt();
                rho.push(2.0 * s / (root + 1.0));
                first.push(1.0 / root);
                second.push(-0.5 / super::num::pow(root, 3.0));
            }
            "huber" => {
                let outside = s > 1.0;
                let root = s.sqrt();
                let inverse = if root != 0.0 { 1.0 / root } else { 1.0 };
                rho.push(if outside { 2.0 * root - 1.0 } else { s });
                first.push(if outside { inverse } else { 1.0 });
                second.push(if outside { -0.5 * super::num::pow(inverse, 3.0) } else { 0.0 });
            }
            "cauchy" => {
                let f = 1.0 / (1.0 + s);
                rho.push(s.ln_1p());
                first.push(f);
                second.push(-(f * f));
            }
            _ => {
                let denominator = 1.0 + s * s;
                rho.push(s.atan());
                first.push(1.0 / denominator);
                second.push(-2.0 * s / (denominator * denominator));
            }
        }
    }
    let weight: Vec<f64> = (0..squared.len()).map(|i| pmax_np(first[i] + 2.0 * second[i] * squared[i], EPSILON)).collect();
    (rho, first, weight)
}

fn pmax_np(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `_covariance_from_information` for one matrix (NumPy `eigh` of the
/// matrix normalised by its diagonal): rank and identifiability on that
/// equilibrated matrix (identify.rs), an undetermined parameter's row and
/// column NaN, the rest standing.
fn covariance_from_information(matrix: &[f64], count: usize, reduced: f64, observations: usize) -> (Vec<f64>, bool) {
    let invalid = (vec![f64::NAN; count * count], false);
    if count == 0 || observations <= count || !reduced.is_finite() || reduced < 0.0 {
        return invalid;
    }
    let Ok(Some(identified)) = super::identify::from_information(count, matrix, count) else { return invalid };
    let result = identified.covariance(reduced);
    let defined = &identified.defined;
    if (0..count).any(|i| defined[i] && (result[i * count + i] < 0.0 || (0..count).any(|j| defined[j] && !result[i * count + j].is_finite()))) {
        return invalid;
    }
    (result, true)
}

/// One spot's cold seeds from the proxy's moments, written through the layout (a parameter two
/// slots share takes their mean), and the bounds the moments allow; nothing for a group of spots,
/// whose seeds are the caller's.
fn moment_seeds(layout: &SpotLayout, coords: &Axes, observations: &[f64], valid: &[bool], seeds: &mut Seeds, lower: &mut [f64], upper: &mut [f64]) -> Zr<i64> {
    if layout.spots() != 1 || (0 < seeds.rows && seeds.rows < 2) {
        return Ok(0);
    }
    let Some((rows, ranges)) = spot_moments(coords, observations, valid)? else { return Ok(0) };
    // The moments' order, `[amplitude, offset, radius_x, radius_y, center_x, center_y]`, slot by slot.
    let slots = [layout.amplitude(0), layout.offset(), layout.radius(0), layout.radius(1), layout.center(0, 0), layout.center(0, 1)];
    for parameter in 0..lower.len() {
        let reading: Vec<usize> = (0..6).filter(|&i| slots[i] == parameter).collect();
        if reading.is_empty() {
            continue;
        }
        let low = reading.iter().map(|&i| ranges[i].0).fold(f64::INFINITY, f64::min);
        let high = reading.iter().map(|&i| ranges[i].1).fold(f64::NEG_INFINITY, f64::max);
        lower[parameter] = pmax(lower[parameter], low);
        upper[parameter] = super::num::pmin(upper[parameter], high);
        for (row, values) in rows.iter().enumerate().take(seeds.rows) {
            seeds.set(row, parameter, reading.iter().map(|&i| values[i]).sum::<f64>() / reading.len() as f64);
        }
    }
    Ok(if seeds.rows == 0 { 0 } else { 2 })
}

// --------------------------------------------------------------------------
// The batch owner
// --------------------------------------------------------------------------

/// A cell's requested bounds: `mask` marks the parameters they replace the model's for.
#[derive(Debug, Clone)]
struct Requested {
    lower: Vec<f64>,
    upper: Vec<f64>,
    mask: Vec<bool>,
}

struct StageItem<'a> {
    data: &'a RegularImageFitInput,
    pixels: &'a [Pixels; 2],
}

struct StageSolution {
    parameters: Vec<f64>,
    raw_rss: f64,
    status: i32,
    success: bool,
    information: Option<Option<Vec<f64>>>,
    diagnostics: SolveDiagnostics,
    /// The bounds the solve kept to.
    lower: Vec<f64>,
    upper: Vec<f64>,
}

/// The parameters a solve left on a bound: within its step tolerance of it (SciPy's `active_mask`).
fn at_bounds(values: &[f64], lower: &[f64], upper: &[f64]) -> Vec<bool> {
    let near = |distance: f64, bound: f64| bound.is_finite() && distance <= trf::TOLERANCE * bound.abs().max(1.0);
    values.iter().zip(lower.iter().zip(upper)).map(|(&value, (&low, &high))| near(value - low, low) || near(high - value, high)).collect()
}

#[allow(clippy::too_many_arguments)]
fn solve_stage(
    layout: &SpotLayout,
    model: &FitModelSpec,
    items: &[(usize, StageItem)],
    seeds: Option<&[(usize, Vec<f64>)]>,
    refinement: bool,
    base_lower: &[f64],
    base_upper: &[f64],
    requested: &[Requested],
    authored_initial: Option<&[f64]>,
    warm: &[Option<Vec<f64>>],
    options: &FitOptions,
    check: &Check,
) -> Result<Vec<(usize, StageSolution)>, FitError> {
    let loss = super::models::loss_code(&options.loss).expect("validated loss");
    let coarse = !refinement && options.loss == "linear";
    let (ftol, xtol, gtol) = if coarse { (PROXY_TOL, PROXY_TOL, PROXY_TOL) } else { (IMAGE_FTOL, IMAGE_FTOL, IMAGE_GTOL) };
    let requested_for = |cell: usize| if requested.len() == 1 { &requested[0] } else { &requested[cell] };
    // Cells sharing axes and shape form one group, solved group after
    // group with the oracle's two checks before each; a group's cells
    // solve in parallel.
    let mut groups: Vec<Vec<&(usize, StageItem)>> = Vec::new();
    for entry in items {
        let same = |other: &&(usize, StageItem)| {
            let (a, b) = (other.1.data, entry.1.data);
            a.height() == b.height() && a.width() == b.width() && a.x.iter().zip(b.x.iter()).all(|(p, q)| p.to_bits() == q.to_bits()) && a.y.iter().zip(b.y.iter()).all(|(p, q)| p.to_bits() == q.to_bits())
        };
        match groups.iter_mut().find(|group| same(&group[0])) {
            Some(group) => group.push(entry),
            None => groups.push(vec![entry]),
        }
    }
    let mut out = Vec::with_capacity(items.len());
    for group in groups {
    check.check()?;
    check.check()?;
    // `direct_seed`: the proxy's warm starts, checked group by group.
    let group_warm: Vec<Option<Vec<f64>>> = group
        .iter()
        .map(|entry| match (&warm[entry.0], refinement) {
            (Some(start), false) => warm_seed(model, start).map(Some),
            _ => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    let solutions: Vec<(usize, Result<StageSolution, FitError>)> = group
        .par_iter()
        .zip(group_warm.par_iter())
        .map(|(entry, warm_seed)| {
            let (cell, item) = (&entry.0, &entry.1);
            // Each cell is checked before it starts, as a compiled bucket's are: a group of many
            // patches (a run's batch shares one pixel grid) does not keep a Stop waiting.
            if let Err(error) = check.check() {
                return (*cell, Err(error));
            }
            let requested = requested_for(*cell);
            let data = item.data;
            let (height, width) = (data.height(), data.width());
            let points = height * width;
            // The refinement reads its plane centred on the first usable
            // sample; the proxy reads its own float copy as it is.
            let context = refinement.then(|| centred_context(&data.observations, data.valid_mask.as_deref(), width));
            let plane = Plane { samples: &data.observations, reference: context.map_or(0.0, |c| c[0]) };
            let all_finite = data.valid_mask.is_none() && (!data.observations.is_float() || (refinement && context.is_some_and(|c| c[3] == points as f64)));
            // `None` when every sample is valid, which a camera frame is.
            let valid: Option<Scratch<bool>> = if all_finite {
                None
            } else {
                Some(Scratch::collected(points, (0..points).map(|p| data.valid_mask.as_ref().is_none_or(|m| m[p]) && (plane.samples.get(p) - plane.reference).is_finite())))
            };
            let (mut lower, mut upper) = (base_lower.to_vec(), base_upper.to_vec());
            if refinement {
                // The radii reach down to half a sample pitch; each centre stays on the image.
                for (axis, coordinates) in [(0, &data.x), (1, &data.y)] {
                    let resolution = pitch(coordinates).unwrap_or(EPSILON);
                    let floor = pmax(0.5 * resolution, EPSILON);
                    let index = layout.radius(axis);
                    lower[index] = if axis == 1 && layout.radius(0) == index { super::num::pmin(lower[index], floor) } else { floor };
                }
                let (xl, xh) = super::shared::min_max(&data.x);
                let (yl, yh) = super::shared::min_max(&data.y);
                for k in 0..layout.spots() {
                    (lower[layout.center(k, 0)], upper[layout.center(k, 0)]) = (xl, xh);
                    (lower[layout.center(k, 1)], upper[layout.center(k, 1)]) = (yl, yh);
                }
            }
            let free_mask: Vec<bool> = (0..lower.len()).map(|i| !(requested.mask[i] && requested.lower[i] == requested.upper[i])).collect();
            let free_indices: Vec<usize> = (0..lower.len()).filter(|&i| free_mask[i]).collect();
            let authored: Option<Vec<Vec<f64>>> = match seeds {
                Some(list) => list.iter().find(|(c, _)| c == cell).map(|(_, s)| vec![s.clone()]),
                None => authored_initial.map(|row| vec![row.to_vec()]),
            };
            // The proxy's moments read expanded coordinates and its own float
            // values; the refinement prepares nothing.
            let (expanded_x, expanded_y) = if refinement {
                (Scratch::filled(1, 0.0), Scratch::filled(1, 0.0))
            } else {
                (Scratch::collected(points, (0..points).map(|p| data.x[p % width])), Scratch::collected(points, (0..points).map(|p| data.y[p / width])))
            };
            let axes = Axes::two(&expanded_x, &expanded_y);
            let mut prepare = |block: &mut [f64], rows: usize, lower: &mut [f64], upper: &mut [f64]| -> Zr<i64> {
                if refinement {
                    return Ok(0);
                }
                let mut seeds = Seeds { data: block, rows, cols: lower.len() };
                // `np.asarray(source, dtype=np.float64)`: a frame small enough
                // to be its own proxy is still read as floats here.
                let converted: Vec<f64>;
                let values: &[f64] = match &data.observations {
                    Samples::F64(values) => values,
                    other => {
                        converted = other.to_f64();
                        &converted
                    }
                };
                let everywhere: Vec<bool>;
                let valid: &[bool] = match &valid {
                    Some(valid) => valid,
                    None => {
                        everywhere = vec![true; points];
                        &everywhere
                    }
                };
                let count = moment_seeds(layout, &axes, values, valid, &mut seeds, lower, upper)?;
                regular_resolution_floor(&expanded_x, &expanded_y, layout.radius(0), lower);
                regular_resolution_floor(&expanded_x, &expanded_y, layout.radius(1), lower);
                Ok(count)
            };
            const MAX_CANDIDATES: usize = 2;
            let prepared = match trf::prepare_one(&mut prepare, &lower, &upper, &requested.lower, &requested.upper, &requested.mask, warm_seed.as_deref(), authored.as_deref(), &free_mask, MAX_CANDIDATES, 1 + MAX_CANDIDATES) {
                Ok(p) => p,
                Err(_) => return (*cell, Err(FitError::ZeroDivision)),
            };
            let selected = valid.as_ref().map_or(points, |valid| valid.iter().filter(|&&v| v).count());
            let objective = GridObjective { layout, pixels: [&item.pixels[0], &item.pixels[1]], plane, valid: valid.as_deref().map(|v| &v[..]), context, loss_code: loss, selected,
                                            observed_sum: OnceLock::new(), memo: Memo::default(), proxy: !refinement };
            let budget = options.evaluation_budget(points);
            let solution = trf::solve_cell(&objective, &prepared.seeds, &prepared.lower, &prepared.upper, &free_indices, budget, ftol, xtol, gtol, warm_seed.is_some(), prepared.status);
            let mut raw_rss = solution.raw_rss;
            let mut information = None;
            if refinement && options.loss == "linear" {
                if let Some(c) = context {
                    if c[3] == points as f64 {
                        let mut centred = solution.parameters.clone();
                        centred[layout.offset()] -= c[0];
                        let (matrix, rss) = information_and_rss(layout, objective.pixels, &centred, &objective.plane);
                        raw_rss = rss;
                        information = Some(if matrix.iter().all(|v| v.is_finite()) { Some(matrix) } else { None });
                    }
                }
            }
            let diagnostics = SolveDiagnostics { status: solution.status, nfev: solution.nfev, njev: solution.njev, iterations: solution.iterations, winner_seed: solution.winner_seed, cost: solution.cost, raw_rss: solution.raw_rss };
            (*cell, Ok(StageSolution { success: solution.status > STATUS_MAX_NFEV, status: solution.status, parameters: solution.parameters, raw_rss, information, diagnostics,
                                       lower: prepared.lower, upper: prepared.upper }))
        })
        .collect();
    for (cell, solution) in solutions {
        out.push((cell, solution?));
    }
    }
    out.sort_by_key(|(cell, _)| *cell);
    Ok(out)
}

/// `_regular_resolution_floor(coordinates, radius_index, lower)`.
fn regular_resolution_floor(x: &[f64], y: &[f64], radius_index: usize, lower: &mut [f64]) {
    let points = x.len();
    let mut width = 1;
    let first_y = y[0];
    while width < points && y[width] == first_y {
        width += 1;
    }
    let mut resolution = f64::INFINITY;
    for column in 1..width {
        resolution = super::num::pmin(resolution, (x[column] - x[column - 1]).abs());
    }
    let height = points / width;
    for row in 1..height {
        resolution = super::num::pmin(resolution, (y[row * width] - y[(row - 1) * width]).abs());
    }
    if !resolution.is_finite() || resolution <= 0.0 {
        resolution = EPSILON;
    }
    lower[radius_index] = pmax(0.5 * resolution, EPSILON);
}

/// How many threads a regular-image fit takes. Its parallel work is a few
/// 64-row stripes per evaluation and two seeds; on live 372 x 460 camera
/// frames 3 threads fit as fast as the whole 16-thread pool on ~1.7 cores
/// instead of ~5.7, and the shared pool stays free
/// for the raster and the other panels. The stripes and seeds are fixed, so
/// the answers do not depend on the count.
const IMAGE_FIT_THREADS: usize = 3;

fn on_image_fit_threads<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(IMAGE_FIT_THREADS)
        .thread_name(|index| format!("zlc-image-fit-{index}")).build().ok());
    match pool { Some(pool) => pool.install(work), None => work() }
}

/// The spot layout a model reads the kernel through.
fn layout_of(model: &FitModelSpec) -> Result<&SpotLayout, FitError> {
    model.spot_layout().ok_or_else(|| FitError::value(format!("{} is not a Gaussian image model", model.model_id)))
}

/// Every regular image of a batch through one proxy-to-full route, on [`IMAGE_FIT_THREADS`] threads:
/// a panel's fit of a Gaussian image model.
pub fn fit_regular_images(
    model: &Arc<FitModelSpec>,
    items: &[Arc<RegularImageFitInput>],
    data_revisions: &[i64],
    request: &FitRequest,
    warm_starts: &[Option<Vec<f64>>],
    options: &FitOptions,
) -> Result<Vec<CellOutcome>, FitError> {
    let (requested_lower, requested_upper) = solver_bounds(model, None, request.bounds.as_ref())?;
    let mask: Vec<bool> = model.parameters.iter().map(|p| request.bounds.as_ref().is_some_and(|b| b.contains(&p.name))).collect();
    let requested = [Requested { lower: requested_lower, upper: requested_upper, mask }];
    let authored_initial = match &request.initial {
        Some(initial) => Some(authored_seed(model, initial)?),
        None => None,
    };
    let (fixed_names, free_indices) = fixed_parameter_partition(model, request.bounds.as_ref());
    let check = Check::new(options.deadline_seconds, request.cancelled);
    let outcomes = on_image_fit_threads(|| fit_images(model, items, data_revisions, &requested, authored_initial.as_deref(), &fixed_names, &free_indices, warm_starts, options, &check))?;
    Ok(outcomes.into_iter().map(|outcome| outcome.map(|fitted| fitted.result)).collect())
}

/// One cell's fit of a Gaussian image model, with the parameters its solve left on a bound.
#[derive(Debug, Clone)]
pub struct SpotFit {
    pub result: FitResult,
    pub at_bound: Vec<bool>,
}

/// A run's groups of spots, one image each, through the same route: `seeds[cell]` its start
/// (every value finite), `bounds[cell]` its `(lower, upper)` -- a NaN keeps the engine's own bound.
/// A cell that cannot be fitted is its failure text.
pub fn fit_spot_groups(
    model: &Arc<FitModelSpec>,
    items: &[Arc<RegularImageFitInput>],
    seeds: &[Vec<f64>],
    bounds: &[(Vec<f64>, Vec<f64>)],
    options: &FitOptions,
    cancelled: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<Vec<Result<SpotFit, String>>, FitError> {
    let count = model.parameters.len();
    if seeds.len() != items.len() || bounds.len() != items.len() || seeds.iter().any(|seed| seed.len() != count) || bounds.iter().any(|(low, high)| low.len() != count || high.len() != count) {
        return Err(FitError::value("spot groups: one seed and one pair of bounds per image, one value per parameter"));
    }
    let (base_lower, base_upper) = solver_bounds(model, None, None)?;
    let requested: Vec<Requested> = bounds.iter().map(|(low, high)| {
        let mask: Vec<bool> = (0..count).map(|i| !low[i].is_nan() || !high[i].is_nan()).collect();
        let pick = |given: &[f64], base: &[f64], i: usize| if mask[i] && !given[i].is_nan() { given[i] } else { base[i] };
        Requested { lower: (0..count).map(|i| pick(low, &base_lower, i)).collect(), upper: (0..count).map(|i| pick(high, &base_upper, i)).collect(), mask }
    }).collect();
    let warm: Vec<Option<Vec<f64>>> = seeds.iter().map(|seed| Some(seed.clone())).collect();
    let revisions = vec![0; items.len()];
    let check = Check::new(options.deadline_seconds, cancelled);
    let free: Vec<usize> = (0..count).collect();
    on_image_fit_threads(|| fit_images(model, items, &revisions, &requested, None, &[], &free, &warm, options, &check))
}

#[allow(clippy::too_many_arguments)]
fn fit_images(
    model: &Arc<FitModelSpec>,
    items: &[Arc<RegularImageFitInput>],
    data_revisions: &[i64],
    requested: &[Requested],
    authored_initial: Option<&[f64]>,
    fixed_names: &[String],
    free_indices: &[usize],
    warm_starts: &[Option<Vec<f64>>],
    options: &FitOptions,
    check: &Check,
) -> Result<Vec<Result<SpotFit, String>>, FitError> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if data_revisions.len() != items.len() || warm_starts.len() != items.len() {
        return Err(FitError::value("regular-image batch metadata must match its cells"));
    }
    let layout = layout_of(model)?;
    let mut outcomes: Vec<Option<Result<SpotFit, String>>> = vec![None; items.len()];
    // Each cell: its image cropped to its valid samples with their pixels, and its proxy.
    #[allow(clippy::type_complexity)]
    let mut prepared: Vec<Option<((CroppedImage, [Pixels; 2]), (RegularImageFitInput, [Pixels; 2]))>> = Vec::with_capacity(items.len());
    for item in items {
        check.check()?;
        let attempt = crop_to_valid_bounds(item, check).and_then(|cropped| {
            let pixels = image_pixels(&cropped.data);
            subsample(&cropped.data, &pixels, SAMPLE_LIMIT, check).map(|proxy| ((cropped, pixels), proxy))
        });
        match attempt {
            Ok(pair) => prepared.push(Some(pair)),
            Err(error @ (FitError::Cancelled | FitError::Deadline)) => return Err(error),
            Err(error) => {
                outcomes[prepared.len()] = Some(Err(error.failure_text()));
                prepared.push(None);
            }
        }
    }
    let (base_lower, base_upper) = solver_bounds(model, None, None)?;
    let active: Vec<usize> = (0..items.len()).filter(|&c| prepared[c].is_some()).collect();
    let entry = |c: usize| prepared[c].as_ref().expect("active");
    let proxy_items: Vec<(usize, StageItem)> = active.iter().map(|&c| (c, StageItem { data: &entry(c).1 .0, pixels: &entry(c).1 .1 })).collect();
    let proxy = solve_stage(layout, model, &proxy_items, None, false, &base_lower, &base_upper, requested, authored_initial, warm_starts, options, check)?;
    let seeds: Vec<(usize, Vec<f64>)> = proxy.iter().map(|(c, s)| (*c, s.parameters.clone())).collect();
    let full_items: Vec<(usize, StageItem)> = active.iter().map(|&c| (c, StageItem { data: &entry(c).0 .0.data, pixels: &entry(c).0 .1 })).collect();
    let full = solve_stage(layout, model, &full_items, Some(&seeds), true, &base_lower, &base_upper, requested, authored_initial, warm_starts, options, check)?;
    check.check()?;
    let parameter_count = model.parameters.len();
    #[allow(clippy::type_complexity)]
    let mut finished: Vec<(usize, Vec<f64>, Vec<bool>, bool, String, usize, f64, Vec<f64>, SolveDiagnostics)> = Vec::new();
    for (cell, solution) in full {
        let diagnostics = solution.diagnostics;
        let ((cropped, pixels), _) = entry(cell);
        let attempt = (|| -> Result<(String, usize, f64, Vec<f64>), FitError> {
            let message = trf::termination_message(solution.status);
            let (raw_rss, information, observation_count) = match &solution.information {
                Some(info) => {
                    let info = info.clone().ok_or_else(|| FitError::FloatingPoint("regular-image information is non-finite".into()))?;
                    (solution.raw_rss, info, cropped.data.observations.len())
                }
                None => {
                    let (_cost, rss, info, count) = striped_objective(layout, pixels, &cropped.data, &solution.parameters, &options.loss, check)?;
                    (rss, info, count)
                }
            };
            if observation_count <= free_indices.len() {
                return Err(too_few_points(model, free_indices.len(), observation_count as i64));
            }
            let degrees = (observation_count - free_indices.len()).max(1) as f64;
            Ok((message, observation_count, raw_rss / degrees, information))
        })();
        match attempt {
            Ok((m, c, r, i)) => {
                let at_bound = at_bounds(&solution.parameters, &solution.lower, &solution.upper);
                finished.push((cell, solution.parameters, at_bound, solution.success, m, c, r, i, diagnostics));
            }
            Err(error @ (FitError::Cancelled | FitError::Deadline)) => return Err(error),
            Err(error) => outcomes[cell] = Some(Err(error.failure_text())),
        }
    }
    check.check()?;
    // The oracle checks again between the covariances and the results;
    // nothing between can fail.
    check.check()?;
    for (cell, parameters, at_bound, success, message, observation_count, reduced, information, diagnostics) in finished {
        let mut covariance = vec![0.0; parameter_count * parameter_count];
        let mut covariance_valid = true;
        if !free_indices.is_empty() {
            let n = free_indices.len();
            let mut free_matrix = vec![0.0; n * n];
            for (a, &i) in free_indices.iter().enumerate() {
                for (b, &j) in free_indices.iter().enumerate() {
                    free_matrix[a * n + b] = information[i * parameter_count + j];
                }
            }
            let (free_covariance, valid) = covariance_from_information(&free_matrix, n, reduced, observation_count);
            covariance_valid = valid;
            for (a, &i) in free_indices.iter().enumerate() {
                for (b, &j) in free_indices.iter().enumerate() {
                    covariance[i * parameter_count + j] = free_covariance[a * n + b];
                }
            }
        }
        let errors: Vec<f64> = (0..parameter_count).map(|i| pmax_np(covariance[i * parameter_count + i], 0.0).sqrt()).collect();
        let ((cropped, pixels), _) = entry(cell);
        let (data, pixels, origin) = (cropped.data.clone(), pixels.clone(), cropped.origin);
        let (result_parameters, result_layout) = (parameters.clone(), layout.clone());
        let deferred = DeferredArrays::new(Box::new(move || result_arrays(&result_layout, &pixels, &data, &result_parameters, observation_count, origin)));
        let outcome = FitResult::new(model.clone(), parameters, errors, covariance, ObservationArrays::Deferred(Arc::new(deferred)), data_revisions[cell] as u64, success, &message, reduced, covariance_valid, fixed_names.to_vec(), ErrorBasis::of(Likelihood::Gaussian, false, observation_count, free_indices.len()))
            .map(|result| SpotFit { result: FitResult { diagnostics: Some(diagnostics), ..result }, at_bound });
        outcomes[cell] = Some(outcome.map_err(|e| e.failure_text()));
    }
    Ok(outcomes.into_iter().map(|o| o.unwrap_or_else(|| Err("regular-image fit failed".into()))).collect())
}

/// What a batch of spot groups fits beside its patches (all in the frame's coordinates, row
/// after row): `amplitudes` `(cells, spots)`, each spot's starting height; `radius` `(2)`, the
/// starting 1/e radii `(R_x, R_y)`; `center_lower` and `center_upper` `(cells, spots, 2)`, each
/// centre's bounds; `radius_bounds` `(2, 2)`, `[[R_x low, high], [R_y low, high]]`; and
/// `amplitude_bounds` `(2)`. A NaN bound is the engine's own.
#[derive(Default, Clone, Copy)]
pub struct SpotGroupInputs<'a> {
    pub amplitudes: Option<&'a [f64]>,
    pub radius: Option<&'a [f64]>,
    pub center_lower: Option<&'a [f64]>,
    pub center_upper: Option<&'a [f64]>,
    pub radius_bounds: Option<&'a [f64]>,
    pub amplitude_bounds: Option<&'a [f64]>,
}

/// What a batch of spot groups answers, a row per cell: the shared `[offset, radius_x,
/// radius_y]` and each spot's `[amplitude, center_x, center_y]` (centres in the frame's
/// coordinates), their standard errors, and whether the solve left each on a bound. A cell that
/// could not be fitted is NaN, `success` false and its reason in `messages`; a padding spot is NaN.
#[derive(Debug, Clone, Default)]
pub struct SpotGroupsAnswer {
    pub shared: Vec<[f64; 3]>,
    pub shared_errors: Vec<[f64; 3]>,
    pub shared_at_bound: Vec<[bool; 3]>,
    pub spots: Vec<Vec<[f64; 3]>>,
    pub spot_errors: Vec<Vec<[f64; 3]>>,
    pub spot_at_bound: Vec<Vec<[bool; 3]>>,
    pub success: Vec<bool>,
    pub reduced_chi_square: Vec<f64>,
    pub messages: Vec<String>,
}

/// The middle of the finite values (NaN without one).
fn finite_median(values: &[f64]) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|value| value.is_finite()).collect();
    if finite.is_empty() { return f64::NAN; }
    finite.sort_by(f64::total_cmp);
    let middle = finite.len() / 2;
    if finite.len() % 2 == 1 { finite[middle] } else { 0.5 * (finite[middle - 1] + finite[middle]) }
}

/// The batch of patches `pixels` `(cells, height, width)` (pixel `(row, column)` at `origin[cell] +
/// (column, row)`, NaN outside a patch), each a group of Gaussian spots that share an offset and
/// their widths, fitted together from `centers` `(cells, spots, 2)` (a row of NaN pads a cell with
/// fewer spots) and `inputs` ([`SpotGroupInputs`], shapes checked by the caller). Cells with as many
/// spots fit as one batch; a cell's offset starts at its median, a missing height at its pixel's
/// light above that, missing radii at the patch's moments. `run.fit`'s spot groups and the spot
/// finder's refinement are this one function.
pub fn fit_spot_patches(pixels: &[f64], [cells, height, width]: [usize; 3], origin: Option<&[f64]>, centre: &[f64], spots: usize,
                        inputs: SpotGroupInputs, cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<SpotGroupsAnswer, FitError> {
    if height == 0 || width == 0 { return Err(FitError::value("run.fit: an image patch cannot be empty")); }
    if pixels.len() != cells * height * width || centre.len() != cells * spots * 2 {
        return Err(FitError::value("spot groups: the patches and their centres disagree in shape"));
    }
    if origin.is_some_and(|origin| origin.len() != cells * 2 || origin.iter().any(|value| !value.is_finite())) {
        return Err(FitError::value("run.fit: origin must be finite"));
    }
    if inputs.radius.is_some_and(|r| r.iter().any(|value| !(*value > 0.0 && value.is_finite()))) {
        return Err(FitError::value("run.fit: radius must be positive and finite"));
    }
    let SpotGroupInputs { amplitudes, radius, center_lower, center_upper, radius_bounds, amplitude_bounds } = inputs;
    let at = |cell: usize| origin.map_or([0.0, 0.0], |origin| [origin[2 * cell], origin[2 * cell + 1]]);
    // Each cell's spots: the rows with a centre (a row with one coordinate is refused).
    let mut present: Vec<Vec<usize>> = Vec::with_capacity(cells);
    for cell in 0..cells {
        let mut list = Vec::new();
        for spot in 0..spots {
            let (x, y) = (centre[(cell * spots + spot) * 2], centre[(cell * spots + spot) * 2 + 1]);
            match (x.is_finite(), y.is_finite()) {
                (true, true) => list.push(spot),
                (false, false) => {}
                _ => return Err(FitError::value("run.fit: a centre has both coordinates or neither")),
            }
        }
        present.push(list);
    }
    let nan3 = [f64::NAN; 3];
    let mut answer = SpotGroupsAnswer {
        shared: vec![nan3; cells], shared_errors: vec![nan3; cells], shared_at_bound: vec![[false; 3]; cells],
        spots: vec![vec![nan3; spots]; cells], spot_errors: vec![vec![nan3; spots]; cells], spot_at_bound: vec![vec![[false; 3]; spots]; cells],
        success: vec![false; cells], reduced_chi_square: vec![f64::NAN; cells], messages: vec![String::new(); cells],
    };
    let (x, y): (Arc<[f64]>, Arc<[f64]>) = ((0..width).map(|column| column as f64).collect(), (0..height).map(|row| row as f64).collect());
    let area = height * width;
    let mut counts: Vec<usize> = present.iter().map(Vec::len).collect();
    counts.sort_unstable();
    counts.dedup();
    for count in counts {
        let members: Vec<usize> = (0..cells).filter(|&cell| present[cell].len() == count).collect();
        if count == 0 {
            for &cell in &members { answer.messages[cell] = "no spot to fit".into(); }
            continue;
        }
        let model = super::spec::gaussian_spots(count);
        let parameters = model.parameters.len();
        let mut items = Vec::with_capacity(members.len());
        let mut seeds = Vec::with_capacity(members.len());
        let mut bounds = Vec::with_capacity(members.len());
        for &cell in &members {
            let patch = &pixels[cell * area..(cell + 1) * area];
            let valid: Vec<bool> = patch.iter().map(|value| value.is_finite()).collect();
            let valid_mask = valid.iter().any(|v| !v).then(|| valid.clone().into());
            items.push(Arc::new(RegularImageFitInput { x: x.clone(), y: y.clone(), observations: Samples::F64(patch.into()), valid_mask, selected_indices: None }));
            let shift = at(cell);
            let offset = finite_median(patch);
            let radii = match radius {
                Some(radius) => [radius[0], radius[1]],
                None => {
                    let (xs, ys): (Vec<f64>, Vec<f64>) = (0..area).map(|p| ((p % width) as f64, (p / width) as f64)).unzip();
                    let observed: Vec<f64> = patch.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
                    match spot_moments(&Axes::two(&xs, &ys), &observed, &valid) {
                        Ok(Some((rows, _))) => [rows[0][2], rows[0][3]],
                        _ => [1.0, 1.0],
                    }
                }
            };
            let mut seed = vec![offset, radii[0], radii[1]];
            let (mut lower, mut upper) = (vec![f64::NAN; parameters], vec![f64::NAN; parameters]);
            if let Some(r) = radius_bounds { (lower[1], upper[1], lower[2], upper[2]) = (r[0], r[1], r[2], r[3]); }
            for (k, &spot) in present[cell].iter().enumerate() {
                let at_spot = (cell * spots + spot) * 2;
                let (cx, cy) = (centre[at_spot] - shift[0], centre[at_spot + 1] - shift[1]);
                let height_at = || {
                    let (column, row) = (cx.round().clamp(0.0, (width - 1) as f64) as usize, cy.round().clamp(0.0, (height - 1) as f64) as usize);
                    let value = patch[row * width + column];
                    if value.is_finite() { value - offset } else { patch.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max) - offset }
                };
                let amplitude = amplitudes.map_or(f64::NAN, |a| a[cell * spots + spot]);
                seed.extend([if amplitude.is_finite() { amplitude } else { height_at() }, cx, cy]);
                if let Some(a) = amplitude_bounds { (lower[3 + 3 * k], upper[3 + 3 * k]) = (a[0], a[1]); }
                for axis in 0..2 {
                    if let Some(c) = center_lower { lower[4 + 3 * k + axis] = c[at_spot + axis] - shift[axis]; }
                    if let Some(c) = center_upper { upper[4 + 3 * k + axis] = c[at_spot + axis] - shift[axis]; }
                }
            }
            seeds.push(seed);
            bounds.push((lower, upper));
        }
        let fitted = fit_spot_groups(&model, &items, &seeds, &bounds, &FitOptions::default(), cancelled)?;
        for (&cell, outcome) in members.iter().zip(fitted) {
            match outcome {
                Ok(fit) => {
                    let (values, errors) = (&fit.result.parameter_values, &fit.result.standard_errors);
                    let shift = at(cell);
                    answer.shared[cell] = [values[0], values[1], values[2]];
                    answer.shared_errors[cell] = [errors[0], errors[1], errors[2]];
                    answer.shared_at_bound[cell] = [fit.at_bound[0], fit.at_bound[1], fit.at_bound[2]];
                    for (k, &spot) in present[cell].iter().enumerate() {
                        let i = 3 + 3 * k;
                        answer.spots[cell][spot] = [values[i], values[i + 1] + shift[0], values[i + 2] + shift[1]];
                        answer.spot_errors[cell][spot] = [errors[i], errors[i + 1], errors[i + 2]];
                        answer.spot_at_bound[cell][spot] = [fit.at_bound[i], fit.at_bound[i + 1], fit.at_bound[i + 2]];
                    }
                    answer.success[cell] = fit.result.success;
                    answer.reduced_chi_square[cell] = fit.result.reduced_chi_square;
                    answer.messages[cell] = fit.result.message;
                }
                Err(message) => answer.messages[cell] = message,
            }
        }
    }
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::FitEngine;
    use crate::fit::FitCell;

    /// A spot of `[amplitude, offset, radius_x, radius_y, center_x, center_y]` on unit pixels,
    /// averaged over each pixel by a fine sub-grid (a check independent of the kernel's erf).
    fn drawn(width: usize, height: usize, spots: &[[f64; 6]], offset: f64) -> Vec<f64> {
        let fine = 512;
        let mut image = vec![offset; width * height];
        for row in 0..height {
            for column in 0..width {
                let mut total = 0.0;
                for spot in spots {
                    let mut x = 0.0;
                    let mut y = 0.0;
                    for s in 0..fine {
                        let t = (s as f64 + 0.5) / fine as f64 - 0.5;
                        x += (-((column as f64 + t - spot[4]) / spot[2]).powi(2)).exp() / fine as f64;
                        y += (-((row as f64 + t - spot[5]) / spot[3]).powi(2)).exp() / fine as f64;
                    }
                    total += spot[0] * x * y;
                }
                image[row * width + column] += total;
            }
        }
        image
    }

    fn noise(state: &mut u64) -> f64 {
        (0..12).map(|_| {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*state >> 40) as f64 / (1u64 << 24) as f64
        }).sum::<f64>() - 6.0
    }

    fn fit(model: &str, width: usize, height: usize, image: Vec<f64>) -> FitResult {
        let engine = FitEngine::default();
        let model = engine.registry.get(model).unwrap();
        let input = RegularImageFitInput::new((0..width).map(|c| c as f64).collect(), (0..height).map(|r| r as f64).collect(), image, None, None).unwrap();
        engine.fit(&model, &FitCell::image(input), &FitRequest::default()).unwrap()
    }

    /// Each pixel of a row (its edges shared with its neighbours), a lone pixel and one of no width.
    #[test]
    fn a_pixel_average_matches_its_quadrature_and_its_derivatives() {
        let row = Pixels::of(&[-10.0, -9.0, -8.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 1.0);
        let mut cases: Vec<(Pixels, usize, f64, f64)> = (0..row.len()).flat_map(|i| [(0.2, 0.7), (0.0, 1.3), (0.4, 2.0), (0.0, 40.0)].map(|(c, r)| (row.clone(), i, c, r))).collect();
        cases.push((Pixels { low: vec![3.5], high: vec![4.5] }, 0, 0.0, 1.3));
        cases.push((Pixels { low: vec![1.0], high: vec![1.0] }, 0, 0.3, 0.8));
        for (pixels, index, centre, radius) in cases {
            let (low, high) = (pixels.low[index], pixels.high[index]);
            let averages = pixel_averages(&pixels, centre, radius);
            let (value, radius_term, centre_term) = (averages[0][index], averages[1][index], averages[2][index]);
            let quadrature = |c: f64, r: f64| {
                if high == low { return (-((low - c) / r).powi(2)).exp() }
                let steps = 200000;
                (0..steps).map(|s| low + (high - low) * (s as f64 + 0.5) / steps as f64).map(|t| (-((t - c) / r).powi(2)).exp()).sum::<f64>() / steps as f64
            };
            assert!((value - quadrature(centre, radius)).abs() <= 1e-8 * value.max(1e-300), "{low} {high}: {value} vs {}", quadrature(centre, radius));
            let h = 1e-6;
            let numeric_radius = (quadrature(centre, radius + h) - quadrature(centre, radius - h)) / (2.0 * h);
            let numeric_centre = (quadrature(centre + h, radius) - quadrature(centre - h, radius)) / (2.0 * h);
            assert!((radius_term - numeric_radius).abs() <= 1e-6 * (1.0 + numeric_radius.abs()), "{radius_term} vs {numeric_radius}");
            assert!((centre_term - numeric_centre).abs() <= 1e-6 * (1.0 + numeric_centre.abs()), "{centre_term} vs {numeric_centre}");
        }
    }

    /// The pixel average: a narrow spot's fitted radius is its own, not widened by the pixel; a point
    /// sample's Gaussian (the former kernel) reads the pixel's width into it, `sigma^2 + 1/12`.
    #[test]
    fn image_spots_narrow_and_wide_keep_their_own_width() {
        for (sigma, size) in [(1.0, 15), (5.0, 61)] {
            let radius = std::f64::consts::SQRT_2 * sigma;
            let truth = [900.0, 0.0, radius, radius * 1.1, (size / 2) as f64 + 0.3, (size / 2) as f64 - 0.2];
            let image = drawn(size, size, &[truth], 100.0);
            let result = fit("anisotropic_gaussian_center", size, size, image.clone());
            assert!(result.success);
            let p = &result.parameter_values;
            for (index, want) in [(2, truth[2]), (3, truth[3]), (4, truth[4]), (5, truth[5]), (0, truth[0]), (1, 100.0)] {
                assert!((p[index] - want).abs() <= 1e-6 * want.abs().max(1.0), "sigma {sigma} parameter {index}: {} vs {want}", p[index]);
            }
            let radial = fit("radial_gaussian_center", size, size, drawn(size, size, &[[900.0, 0.0, radius, radius, truth[4], truth[5]]], 100.0));
            assert!(radial.success && (radial.parameter_values[2] - radius).abs() <= 1e-6 * radius, "{:?}", radial.parameter_values);
        }
    }

    /// The radial model is the anisotropic one with `R_y` read from `R_x`: on a round spot with noise
    /// both find the same centre, and the radial radius sits between the two anisotropic ones.
    #[test]
    fn image_radial_is_the_anisotropic_kernel_with_one_radius() {
        let size = 21;
        let mut state = 3;
        let image: Vec<f64> = drawn(size, size, &[[400.0, 0.0, 2.2, 2.2, 10.4, 9.7]], 50.0).into_iter().map(|v| v + 3.0 * noise(&mut state)).collect();
        let anisotropic = fit("anisotropic_gaussian_center", size, size, image.clone());
        let radial = fit("radial_gaussian_center", size, size, image);
        assert!(anisotropic.success && radial.success);
        let (a, r) = (&anisotropic.parameter_values, &radial.parameter_values);
        assert!((a[4] - r[3]).abs() < 0.02 && (a[5] - r[4]).abs() < 0.02, "{a:?} {r:?}");
        assert!(r[2] >= a[2].min(a[3]) - 1e-3 && r[2] <= a[2].max(a[3]) + 1e-3, "{a:?} {r:?}");
        assert!(radial.standard_errors.iter().all(|e| e.is_finite() && *e > 0.0));
    }

    /// A group of overlapping spots with shared widths, each centre bounded near its seed, the
    /// masked edge of a patch, and a bound the solve reaches.
    #[test]
    fn image_spot_groups_recover_overlapping_spots_and_flag_bounds() {
        let (width, height) = (17, 15);
        let truths = [[300.0, 0.0, 1.7, 1.5, 6.3, 7.2], [180.0, 0.0, 1.7, 1.5, 9.1, 6.6], [90.0, 0.0, 1.7, 1.5, 11.6, 9.4]];
        let mut state = 11;
        let mut image: Vec<f64> = drawn(width, height, &truths, 20.0).into_iter().map(|v| v + 0.5 * noise(&mut state)).collect();
        for row in 0..height { image[row * width + width - 1] = f64::NAN; }
        let valid: Vec<bool> = image.iter().map(|v| v.is_finite()).collect();
        let input = Arc::new(RegularImageFitInput::new((0..width).map(|c| c as f64).collect(), (0..height).map(|r| r as f64).collect(), image, Some(valid), None).unwrap());
        let model = super::super::spec::gaussian_spots(3);
        let mut seed = vec![20.0, 2.0, 2.0];
        let mut lower = vec![f64::NAN; 12];
        let mut upper = vec![f64::NAN; 12];
        for (k, truth) in truths.iter().enumerate() {
            let (cx, cy) = (truth[4].round(), truth[5].round());
            seed.extend([truth[0] * 0.8, cx, cy]);
            (lower[3 + 3 * k], upper[3 + 3 * k]) = (0.0, f64::INFINITY);
            (lower[4 + 3 * k], upper[4 + 3 * k]) = (cx - 1.0, cx + 1.0);
            (lower[5 + 3 * k], upper[5 + 3 * k]) = (cy - 1.0, cy + 1.0);
        }
        let options = FitOptions::default();
        let fitted = fit_spot_groups(&model, &[input.clone()], &[seed.clone()], &[(lower.clone(), upper.clone())], &options, None).unwrap().remove(0).unwrap();
        assert!(fitted.result.success, "{}", fitted.result.message);
        let p = &fitted.result.parameter_values;
        assert!((p[0] - 20.0).abs() < 0.3 && (p[1] - 1.7).abs() < 0.02 && (p[2] - 1.5).abs() < 0.02, "{p:?}");
        for (k, truth) in truths.iter().enumerate() {
            let e = &fitted.result.standard_errors;
            for (index, want) in [(3 + 3 * k, truth[0]), (4 + 3 * k, truth[4]), (5 + 3 * k, truth[5])] {
                assert!((p[index] - want).abs() < 5.0 * e[index], "spot {k} parameter {index}: {} ± {} vs {want}", p[index], e[index]);
            }
        }
        assert!(!fitted.at_bound.iter().any(|&b| b), "{:?}", fitted.at_bound);
        // A width held below the truth ends on its bound.
        (lower[1], upper[1]) = (0.5, 1.2);
        let held = fit_spot_groups(&model, &[input], &[seed], &[(lower, upper)], &options, None).unwrap().remove(0).unwrap();
        assert!(held.at_bound[1] && (held.result.parameter_values[1] - 1.2).abs() < 1e-6, "{:?} {:?}", held.at_bound, held.result.parameter_values);
    }

    /// The closed form and the point-by-point pass are one objective: the same cost, gradient and
    /// information, for a group of spots and for the radial layout, all parameters free or some.
    #[test]
    fn image_closed_form_and_point_pass_are_one_objective() {
        let (width, height) = (9, 7);
        let x: Vec<f64> = (0..width).map(|c| c as f64).collect();
        let y: Vec<f64> = (0..height).map(|r| r as f64).collect();
        let pixels = [Pixels::of(&x, 1.0), Pixels::of(&y, 1.0)];
        let mut state = 9;
        let image: Vec<f64> = (0..width * height).map(|_| 10.0 + noise(&mut state)).collect();
        let samples = Samples::F64(image.clone().into());
        let plane = Plane { samples: &samples, reference: 0.0 };
        let total: f64 = image.iter().sum();
        let cases: [(SpotLayout, Vec<f64>, Vec<usize>); 3] = [
            (SpotLayout::in_order(2), vec![9.0, 1.3, 1.1, 5.0, 3.2, 3.1, 4.0, 5.4, 3.6], (0..9).collect()),
            (SpotLayout::new(vec![1, 2, 2, 0, 3, 4]), vec![5.0, 9.0, 1.4, 4.1, 2.9], (0..5).collect()),
            (SpotLayout::in_order(2), vec![9.0, 1.3, 1.1, 5.0, 3.2, 3.1, 4.0, 5.4, 3.6], vec![1, 2, 4, 6, 8]),
        ];
        for (layout, parameters, free) in cases {
            let spots = Spots::read(&layout, [&pixels[0], &pixels[1]], &parameters).unwrap();
            let n = free.len();
            let (mut g1, mut i1, mut g2, mut i2, mut row) = (vec![0.0; n], vec![0.0; n * n], vec![0.0; n], vec![0.0; n * n], vec![0.0; n]);
            let closed = linear_objective(&layout, Some((&plane, &Memo::default())), &parameters, &spots, &free, &mut g1, &mut i1, true, None, &|| total, false);
            let terms = parameter_terms(&layout, parameters.len(), &spots.amplitudes);
            let pass = GeneralPass { reference: 0.0, valid: None, spots: &spots, offset: spots.offset, terms: &terms, loss_code: LOSS_LINEAR, free: &free, derivatives: true };
            let point = pass.run::<true, f64>(&image, &mut g2, &mut i2, &mut row).unwrap();
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()));
            assert!(close(closed.1, point.1), "{closed:?} {point:?}");
            assert!(g1.iter().zip(&g2).all(|(a, b)| close(*a, *b)), "{g1:?} {g2:?}");
            assert!(i1.iter().zip(&i2).all(|(a, b)| close(*a, *b)), "{i1:?} {i2:?}");
        }
    }
}
