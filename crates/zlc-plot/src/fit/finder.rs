//! The camera spot finder: where the spots of a stack of frames are, one rule for every caller.
//!
//! A spot announces itself in three independent ways, and the finder admits any of them, each
//! against a bar measured on the run's own background and set family-wise (half a false site
//! expected anywhere in the run):
//!
//! * IN THE AVERAGE. A spot that is lit in many frames stands out of the run's average, whose
//!   noise falls as the root of the frame count.
//! * BETWEEN NEIGHBOURING FRAMES. A spot that switches on or off (an atom loading, a tone sweeping
//!   through a resonance) makes one spatially shaped change between two neighbouring frames;
//!   repeated moderate changes count against a binomial bar, one large change against the
//!   family-wise bar over every pixel and transition.
//! * IN ONE FRAME. A spot lit in only a few frames is a local maximum of one frame's band-pass,
//!   judged against that frame's background scatter and the family-wise bar over every pixel and
//!   frame.
//!
//! Integer counts cannot measure a scatter below their own rounding: a camera clipped at its black
//! level reads most background pixels as exactly 0, the robust scatter there is 0, and a lone
//! count would stand out by any number of sigmas. So every scatter is bounded below by the
//! rounding to whole counts, `step / sqrt(12)` a pixel, carried through the filter it is read
//! through (and through the average's frame count). Nor is clipped integer noise Gaussian: the
//! counts above a black level carry a heavier upper tail than its robust scatter predicts, so the
//! single-change and single-frame bars are also never below the run's own measured tail -- an
//! exponential fitted to the largest background events (outside every certain spot), extrapolated
//! to the family-wise rate.
//!
//! Every admitted place is refined to a subpixel centre by the engine's spot groups
//! ([`fit_spot_patches`]) on the image it is plainest in -- the run's average, or the
//! maximum-minus-minimum image for a spot lit in only a few frames -- and one merge rule makes one
//! site of all of them: a place whose refined centre lies inside a stronger kept spot's
//! one-sigma core is that spot. A place is fitted from the maximum of the light it lies on (a change
//! or a single frame can peak on a spot's flank), with its measured neighbours, until nothing more
//! merges.
//!
//! The filters are SciPy's (`gaussian_filter` with `mode="reflect"` and `truncate=4`,
//! `uniform_filter` and `maximum_filter` with `mode="nearest"`) and the statistics NumPy's
//! (`median`, `quantile` by linear interpolation), element by element in their order of
//! operations: the calibration's detector this replaced gives the same answer on its inputs.

use std::f64::consts::SQRT_2;

use rayon::prelude::*;
use zlc_core::scientific::numeric::{sum_f64, Widen};

use super::num::{erfc, lgamma};
use super::result::FitError;
use super::spots::{fit_spot_patches, SpotGroupInputs};

/// The scale of a normal distribution's median absolute deviation.
const MAD_SCALE: f64 = 1.4826;
/// How many false sites a bar lets through anywhere in a run of pure background.
const EXPECTED_FALSE_SITES: f64 = 0.5;
/// The run's sums are taken over blocks of frames of at most this many bytes of float64 (each
/// block summed frame after frame, the blocks then added): the calibration's grouping, kept so
/// that its sums are the same numbers.
const SUM_BLOCK_BYTES: usize = 16_000_000;
/// The least significance an event is kept at for measuring the tail of its statistic.
const EVENT_LEVEL: f64 = 3.0;
/// How many of the background's largest events the tail is measured on, at most.
const TAIL_EVENTS: usize = 3000;
/// A place whose evidence would come from noise once in this many runs is certainly a spot: its
/// footprint is no background for the tail.
const CERTAIN: f64 = 1000.0;
/// The working memory frames in flight may take.
const WORK_BYTES: usize = 3 << 29;
/// Float64 arrays of a frame's size each frame in flight holds at most.
const ARRAYS_PER_FRAME: usize = 12;

/// A stack of frames `(frames, height, width)` read one frame (or part of one) at a time.
pub trait FrameSource: Sync {
    /// `[frames, height, width]`.
    fn shape(&self) -> [usize; 3];
    /// Pixels `start..start + into.len()` of `frame`, row after row, widened to float64.
    fn read(&self, frame: usize, start: usize, into: &mut [f64]);
}

/// A stack held in memory in the camera's own storage.
pub struct Stack<'a, T> {
    values: &'a [T],
    shape: [usize; 3],
}

impl<'a, T: Widen> Stack<'a, T> {
    pub fn new(values: &'a [T], shape: [usize; 3]) -> Result<Self, FitError> {
        if shape.contains(&0) || shape.iter().try_fold(1usize, |size, &n| size.checked_mul(n)) != Some(values.len()) {
            return Err(FitError::value(format!("spot finder: {} values are not a non-empty stack of frames {shape:?}", values.len())));
        }
        Ok(Stack { values, shape })
    }
}

impl<T: Widen> FrameSource for Stack<'_, T> {
    fn shape(&self) -> [usize; 3] { self.shape }
    fn read(&self, frame: usize, start: usize, into: &mut [f64]) {
        let (at, count) = (frame * self.shape[1] * self.shape[2] + start, into.len());
        for (out, value) in into.iter_mut().zip(&self.values[at..at + count]) { *out = value.widen(); }
    }
}

/// How to look for spots.
#[derive(Debug, Clone, Copy)]
pub struct FinderOptions {
    /// The optics: the standard deviation of one spot's image, in pixels.
    pub spot_sigma: f64,
    /// The least significance any evidence must reach, in its own sigmas (the family-wise bars
    /// raise it where the run's size requires).
    pub detection_sigma: f64,
    /// The box the caller will read round each site: no place nearer the border is a candidate.
    pub measurement_radius: usize,
    /// Electrons per input number when known: a frame change then also carries the source's own
    /// photon noise.
    pub electrons_per_count: Option<f64>,
    /// The step the input numbers come in: 1 for raw integer counts, 0 for continuous data.
    pub count_step: f64,
}

impl FinderOptions {
    fn check(&self) -> Result<(), FitError> {
        let positive = |value: f64| value > 0.0 && value.is_finite();
        if !positive(self.spot_sigma) { return Err(FitError::value("spot finder: spot_sigma must be positive and finite")); }
        if !positive(self.detection_sigma) { return Err(FitError::value("spot finder: detection_sigma must be positive and finite")); }
        if self.electrons_per_count.is_some_and(|value| !positive(value)) {
            return Err(FitError::value("spot finder: electrons_per_count must be positive and finite"));
        }
        if !(self.count_step >= 0.0 && self.count_step.is_finite()) {
            return Err(FitError::value("spot finder: count_step must be zero or a positive step"));
        }
        Ok(())
    }
}

/// The sites found, strongest evidence first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FoundSpots {
    /// Each site's centre `(x, y)` in the frame's pixels.
    pub centers: Vec<[f64; 2]>,
    /// Its spot's standard deviations `(sigma_x, sigma_y)` where its fit measured them, else NaN.
    pub sigmas: Vec<[f64; 2]>,
    /// How far its strongest evidence stands out of the noise, in that evidence's sigmas.
    pub quality: Vec<f64>,
    /// The frame where the site's band-passed light is largest.
    pub brightest_frame: Vec<usize>,
}

// ------------------------------------------------------------------ filters

/// SciPy's `reflect` extension (`dcba|abcd|dcba`, repeated).
fn reflect(index: isize, length: usize) -> usize {
    let period = 2 * length as isize;
    let folded = index.rem_euclid(period);
    if folded < length as isize { folded as usize } else { (period - 1 - folded) as usize }
}

/// SciPy's `nearest` extension.
fn nearest(index: isize, length: usize) -> usize { index.clamp(0, length as isize - 1) as usize }

/// `scipy.ndimage._gaussian_kernel1d(sigma, 0, int(4 * sigma + 0.5))`.
fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as i64;
    let factor = -0.5 / (sigma * sigma);
    let phi: Vec<f64> = (-radius..=radius).map(|x| (factor * (x * x) as f64).exp()).collect();
    let total = sum_f64(&phi);
    phi.iter().map(|value| value / total).collect()
}

/// `correlate1d` of a symmetric kernel along the rows (x), `mode="reflect"`: each output is the
/// centre tap, then the pairs of taps from the outermost in, as SciPy adds them.
fn correlate_x(input: &[f64], height: usize, width: usize, kernel: &[f64]) -> Vec<f64> {
    let radius = kernel.len() / 2;
    let mut out = vec![0.0; height * width];
    let mut line = vec![0.0; width + 2 * radius];
    for y in 0..height {
        let row = &input[y * width..(y + 1) * width];
        for (i, value) in line.iter_mut().enumerate() { *value = row[reflect(i as isize - radius as isize, width)]; }
        for (i, value) in out[y * width..(y + 1) * width].iter_mut().enumerate() {
            let c = i + radius;
            let mut total = line[c] * kernel[radius];
            for j in (1..=radius).rev() { total += (line[c - j] + line[c + j]) * kernel[radius - j]; }
            *value = total;
        }
    }
    out
}

/// [`correlate_x`] along the columns (y).
fn correlate_y(input: &[f64], height: usize, width: usize, kernel: &[f64]) -> Vec<f64> {
    let radius = kernel.len() / 2;
    let mut out = vec![0.0; height * width];
    for y in 0..height {
        let row = &mut out[y * width..(y + 1) * width];
        for (value, centre) in row.iter_mut().zip(&input[y * width..(y + 1) * width]) { *value = centre * kernel[radius]; }
        for j in (1..=radius).rev() {
            let (above, below) = (reflect(y as isize - j as isize, height), reflect((y + j) as isize, height));
            let (above, below) = (&input[above * width..(above + 1) * width], &input[below * width..(below + 1) * width]);
            for ((value, a), b) in row.iter_mut().zip(above).zip(below) { *value += (a + b) * kernel[radius - j]; }
        }
    }
    out
}

/// `gaussian_filter` of one frame: along y, then along x.
fn gaussian(frame: &[f64], height: usize, width: usize, kernel: &[f64]) -> Vec<f64> {
    correlate_x(&correlate_y(frame, height, width, kernel), height, width, kernel)
}

/// `uniform_filter1d(mode="nearest")` along x: SciPy's running mean, one tap in and one out a step.
fn uniform_x(input: &[f64], height: usize, width: usize, size: usize) -> Vec<f64> {
    if size <= 1 { return input.to_vec(); }
    let before = size / 2;
    let divisor = size as f64;
    let mut out = vec![0.0; height * width];
    let mut line = vec![0.0; width + size - 1];
    for y in 0..height {
        let row = &input[y * width..(y + 1) * width];
        for (i, value) in line.iter_mut().enumerate() { *value = row[nearest(i as isize - before as isize, width)]; }
        let out = &mut out[y * width..(y + 1) * width];
        let mut running = 0.0;
        for value in &line[..size] { running += value; }
        running /= divisor;
        out[0] = running;
        for l in 1..width {
            running += (line[l + size - 1] - line[l - 1]) / divisor;
            out[l] = running;
        }
    }
    out
}

/// [`uniform_x`] along y.
fn uniform_y(input: &[f64], height: usize, width: usize, size: usize) -> Vec<f64> {
    if size <= 1 { return input.to_vec(); }
    let (before, after) = (size / 2, size - size / 2 - 1);
    let divisor = size as f64;
    let mut out = vec![0.0; height * width];
    let mut running = vec![0.0; width];
    for k in 0..size {
        let source = nearest(k as isize - before as isize, height);
        for (total, value) in running.iter_mut().zip(&input[source * width..(source + 1) * width]) { *total += value; }
    }
    for total in running.iter_mut() { *total /= divisor; }
    out[..width].copy_from_slice(&running);
    for l in 1..height {
        let (entering, leaving) = (nearest((l + after) as isize, height), nearest(l as isize - 1 - before as isize, height));
        let (entering, leaving) = (&input[entering * width..(entering + 1) * width], &input[leaving * width..(leaving + 1) * width]);
        for ((total, a), b) in running.iter_mut().zip(entering).zip(leaving) { *total += (a - b) / divisor; }
        out[l * width..(l + 1) * width].copy_from_slice(&running);
    }
    out
}

/// `uniform_filter(size=(size, size), mode="nearest")`: along y, then along x.
fn uniform(input: &[f64], height: usize, width: usize, size: usize) -> Vec<f64> {
    uniform_x(&uniform_y(input, height, width, size), height, width, size)
}

/// Whether each pixel equals `maximum_filter(size=3, mode="nearest")` there: a local maximum.
fn local_maxima(image: &[f64], height: usize, width: usize) -> Vec<bool> {
    let mut rows = vec![f64::NEG_INFINITY; height * width];
    for y in 0..height {
        let row = &image[y * width..(y + 1) * width];
        for x in 0..width {
            rows[y * width + x] = row[x.saturating_sub(1)].max(row[x]).max(row[(x + 1).min(width - 1)]);
        }
    }
    (0..height * width).map(|p| {
        let (y, x) = (p / width, p % width);
        let column = |y: usize| rows[y * width + x];
        image[p] == column(y.saturating_sub(1)).max(column(y)).max(column((y + 1).min(height - 1)))
    }).collect()
}

/// `binary_dilation(mask, structure=ones((size, size)))` (`size` odd, nothing outside the image).
fn dilate(mask: &[bool], height: usize, width: usize, size: usize) -> Vec<bool> {
    let reach = size / 2;
    let mut rows = vec![false; height * width];
    for y in 0..height {
        let row = &mask[y * width..(y + 1) * width];
        for x in 0..width {
            rows[y * width + x] = row[x.saturating_sub(reach)..(x + reach + 1).min(width)].iter().any(|&v| v);
        }
    }
    (0..height * width).map(|p| {
        let (y, x) = (p / width, p % width);
        (y.saturating_sub(reach)..(y + reach + 1).min(height)).any(|y| rows[y * width + x])
    }).collect()
}

/// The `[radius, ..., radius]` 2-D norm of a separable kernel `outer(a, a)` minus `outer(b, b)`
/// (each centred, `b` the wider or `None`): how much of an independent per-pixel scatter survives it.
fn filter_gain(a: &[f64], b: Option<&[f64]>) -> f64 {
    let dot = |u: &[f64], v: &[f64]| {
        let (ru, rv) = (u.len() / 2, v.len() / 2);
        let reach = ru.min(rv);
        (0..=2 * reach).map(|i| u[ru - reach + i] * v[rv - reach + i]).sum::<f64>()
    };
    let aa = dot(a, a);
    match b {
        None => aa,
        Some(b) => {
            let (ab, bb) = (dot(a, b), dot(b, b));
            (aa * aa - 2.0 * ab * ab + bb * bb).max(0.0).sqrt()
        }
    }
}

// ------------------------------------------------------------------ statistics

/// The `k`-th smallest of `values` (reordered), with the largest of those before it.
fn order_statistic(values: &mut [f64], k: usize) -> (f64, f64) {
    let (left, middle, _) = values.select_nth_unstable_by(k, f64::total_cmp);
    let below = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (below, *middle)
}

/// `np.median` of finite values.
fn median(values: &[f64]) -> f64 {
    let mut work = values.to_vec();
    median_in(&mut work)
}

fn median_in(work: &mut [f64]) -> f64 {
    let n = work.len();
    let (below, middle) = order_statistic(work, n / 2);
    if n % 2 == 1 { middle } else { (below + middle) / 2.0 }
}

/// `np.quantile(values, 0.25)` (linear interpolation), of finite values.
fn lower_quartile_in(work: &mut [f64]) -> f64 {
    let n = work.len();
    let virtual_index = (n - 1) as f64 * 0.25;
    let previous = virtual_index.floor() as usize;
    let gamma = virtual_index - previous as f64;
    let (_, a) = order_statistic(work, previous);
    let b = if previous + 1 < n { work[previous + 1..].iter().copied().fold(f64::INFINITY, f64::min) } else { a };
    let difference = b - a;
    if gamma >= 0.5 { b - difference * (1.0 - gamma) } else { a + difference * gamma }
}

/// The level and the scatter of an image's background, measured where the sources are not.
///
/// A robust spread over the whole picture is not the background's: an array of spots adds its
/// peaks to the upper half and, once band-passed, their dark rings to the lower half. So anything
/// standing clear of the picture's median is set aside with the band-pass's reach (`exclusion`
/// pixels square) round it, and the median and the lower half's spread of the rest are the
/// background's (the whole picture when that leaves too little). The scatter is never below
/// float64's resolution of the picture's largest value.
fn background_scatter(image: &[f64], height: usize, width: usize, exclusion: usize) -> (f64, f64, Vec<bool>) {
    let mut work = image.to_vec();
    let middle = median_in(&mut work);
    let quartile = lower_quartile_in(&mut work);
    let provisional = (MAD_SCALE * (middle - quartile)).max(f64::MIN_POSITIVE);
    let bar = middle + 3.0 * provisional;
    let mut sources: Vec<bool> = image.iter().map(|&value| value >= bar).collect();
    if sources.iter().any(|&s| s) { sources = dilate(&sources, height, width, exclusion); }
    let mut background: Vec<f64> = image.iter().zip(&sources).filter(|&(_, &s)| !s).map(|(&v, _)| v).collect();
    if background.len() < 16.max(image.len() / 20) { background = image.to_vec(); }
    let level = median_in(&mut background);
    let scatter = MAD_SCALE * (level - lower_quartile_in(&mut background));
    let largest = image.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    (level, scatter.max(f64::EPSILON * largest.max(1.0)), sources)
}

/// `erfcinv(y)` for `0 < y <= 1`: Halley's iteration on `erfc` from the normal tail's
/// rational approximation (Abramowitz and Stegun 26.2.23).
fn erfcinv(y: f64) -> f64 {
    if y <= 0.0 { return f64::INFINITY; }
    if y > 1.0 { return -erfcinv(2.0 - y); }
    let t = (-2.0 * (y / 2.0).ln()).sqrt();
    let mut x = (t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)) / SQRT_2;
    for _ in 0..60 {
        let f = erfc(x) - y;
        let slope = -2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp();
        let step = f / (slope + x * f);
        x -= step;
        if step.abs() <= 1e-16 * x.abs().max(1.0) { break; }
    }
    x
}

/// `binom.sf(k - 1, n, p)` for every `k` in `0..=n + 1`: the chance of at least `k` successes.
fn binomial_tails(n: usize, p: f64) -> Vec<f64> {
    let (log_p, log_q) = (p.ln(), (-p).ln_1p());
    let log_n = lgamma(n as f64 + 1.0);
    let log_pmf: Vec<f64> = (0..=n).map(|j| log_n - lgamma(j as f64 + 1.0) - lgamma((n - j) as f64 + 1.0) + j as f64 * log_p + (n - j) as f64 * log_q).collect();
    let mut tails = vec![0.0; n + 2];
    for k in (0..=n).rev() { tails[k] = tails[k + 1] + log_pmf[k].exp(); }
    tails
}

// ------------------------------------------------------------------ the run's evidence

/// What a frame says on its own.
struct FrameWork {
    smoothed: Vec<f64>,
    response: Vec<f64>,
    variance: Option<Vec<f64>>,
    /// Each local maximum of the band-pass standing above the frame's background, `(pixel, z)`.
    bright: Vec<(u32, f64)>,
}

/// Everything one pass over the frames keeps.
struct Evidence {
    total_image: Vec<f64>,
    total_response: Vec<f64>,
    partial_image: Vec<f64>,
    partial_response: Vec<f64>,
    max_raw: Vec<f64>,
    min_raw: Vec<f64>,
    best_response: Vec<f64>,
    best_frame: Vec<u32>,
    /// Change events at or above the detection sigma, a run of hits in consecutive transitions
    /// counted once (the binomial bar counts independent events).
    change_hits: Vec<u32>,
    max_change_z: Vec<f64>,
    single_z: Vec<f64>,
    transitions: usize,
    /// Every one-frame event and every one-change event standing [`EVENT_LEVEL`] or more above
    /// its noise, `(pixel, z)`: the tails the per-event bars are measured on.
    single_events: Vec<(u32, f64)>,
    change_events: Vec<(u32, f64)>,
}

struct Plan {
    frames: usize,
    height: usize,
    width: usize,
    detection_sigma: f64,
    smooth: Vec<f64>,
    background: Vec<f64>,
    variance: Option<(Vec<f64>, f64)>,
    change_window: usize,
    footprint: usize,
    margin: usize,
    frame_floor: f64,
    change_floor: f64,
}

impl Plan {
    fn new(shape: [usize; 3], options: &FinderOptions) -> Self {
        let sigma = options.spot_sigma;
        let background_sigma = (4.0 * sigma).max(sigma + 2.0);
        let smooth = gaussian_kernel(sigma);
        let background = gaussian_kernel(background_sigma);
        // Exactly the finite Gaussian of the smoothing, squared rather than renormalised:
        // Var(sum(w * photons)) = sum(w**2 * photons).
        let variance = options.electrons_per_count.map(|electrons| {
            let radius = (4.0 * sigma + 0.5) as i64;
            let kernel: Vec<f64> = (-radius..=radius).map(|x| { let r = x as f64 / sigma; (-0.5 * (r * r)).exp() }).collect();
            let total = sum_f64(&kernel);
            (kernel.iter().map(|k| { let k = k / total; k * k }).collect(), electrons)
        });
        let rounding = options.count_step / 12f64.sqrt();
        Plan {
            frames: shape[0], height: shape[1], width: shape[2], detection_sigma: options.detection_sigma,
            change_window: 3.max(2 * (1.1775 * sigma).ceil() as usize + 1),
            footprint: 2 * background_sigma.ceil() as usize + 1,
            // A place within a spot's reach of the border has no background to compare against
            // (the filters invent one by extending the edge), and within the caller's box no room
            // to be read.
            margin: 2.max((2.0 * sigma).ceil() as usize).max(options.measurement_radius),
            frame_floor: rounding * filter_gain(&smooth, Some(&background)),
            change_floor: rounding * filter_gain(&smooth, None) * SQRT_2,
            smooth, background, variance,
        }
    }

    fn pixels(&self) -> usize { self.height * self.width }

    /// Whether each pixel may be a candidate: inside the margin.
    fn inside(&self) -> Vec<bool> {
        let (height, width, margin) = (self.height, self.width, self.margin);
        (0..self.pixels()).map(|p| {
            let (row, column) = (p / width, p % width);
            2 * margin < height.min(width) && (margin..height - margin).contains(&row) && (margin..width - margin).contains(&column)
        }).collect()
    }

    /// One frame's smoothing, band-pass, photon variance and bright places.
    fn frame(&self, source: &dyn FrameSource, t: usize) -> Result<FrameWork, FitError> {
        let (height, width) = (self.height, self.width);
        let mut raw = vec![0.0; self.pixels()];
        source.read(t, 0, &mut raw);
        if raw.iter().any(|value| !value.is_finite()) { return Err(FitError::value("spot finder: frames must be finite")); }
        let smoothed = gaussian(&raw, height, width, &self.smooth);
        let broad = gaussian(&raw, height, width, &self.background);
        let mut response: Vec<f64> = smoothed.iter().zip(&broad).map(|(s, b)| s - b).collect();
        drop(broad);
        let baseline = median(&response);
        for value in response.iter_mut() { *value -= baseline; }
        let variance = self.variance.as_ref().map(|(kernel, electrons)| {
            // Only the source's excess photon noise, in the input's units.
            let level = median(&raw);
            let excess: Vec<f64> = raw.iter().map(|value| (value - level).max(0.0) / electrons).collect();
            correlate_x(&correlate_y(&excess, height, width, kernel), height, width, kernel)
        });
        drop(raw);
        let (level, scatter, _) = background_scatter(&response, height, width, self.footprint);
        let noise = scatter.max(self.frame_floor);
        let peaks = local_maxima(&response, height, width);
        let bright = (0..response.len()).filter(|&p| peaks[p]).filter_map(|p| {
            let z = (response[p] - level) / noise;
            (z > 0.0).then_some((p as u32, z))
        }).collect();
        Ok(FrameWork { smoothed, response, variance, bright })
    }

    /// One neighbouring-frame change: each local maximum of its magnitude, `(pixel, z)`, with z > 0.
    fn transition(&self, before: (&[f64], Option<&[f64]>), after: (&[f64], Option<&[f64]>)) -> Vec<(u32, f64)> {
        let (height, width) = (self.height, self.width);
        let changes: Vec<f64> = after.0.iter().zip(before.0).map(|(a, b)| a - b).collect();
        let baseline = median(&changes);
        let magnitude: Vec<f64> = changes.iter().map(|change| (change - baseline).abs()).collect();
        drop(changes);
        let largest = magnitude.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        let noise = (MAD_SCALE * median(&magnitude)).max(f64::EPSILON * largest.max(1.0)).max(self.change_floor);
        let source_variance: Option<Vec<f64>> = match (after.1, before.1) {
            (Some(a), Some(b)) => Some(a.iter().zip(b).map(|(a, b)| a + b).collect()),
            _ => None,
        };
        let window = self.change_window;
        let (outer, inner) = ((window * window) as f64, ((window - 2) * (window - 2)) as f64);
        let wide = uniform(&magnitude, height, width, window);
        let narrow = uniform(&magnitude, height, width, window - 2);
        let peaks = local_maxima(&magnitude, height, width);
        (0..magnitude.len()).filter(|&p| peaks[p]).filter_map(|p| {
            // Score the localized change, not a bright neighbour's broad skirt.
            let ring = (outer * wide[p] - inner * narrow[p]) / (outer - inner);
            let noise = match &source_variance { Some(variance) => (noise * noise + variance[p]).sqrt(), None => noise };
            let z = (magnitude[p] - ring) / noise;
            (z > 0.0).then_some((p as u32, z))
        }).collect()
    }

    /// The pass over the run.
    fn evidence(&self, source: &dyn FrameSource, cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Evidence, FitError> {
        let (frames, pixels) = (self.frames, self.pixels());
        let sum_block = 1.max(frames.min(SUM_BLOCK_BYTES / (pixels * 8)));
        let batch = (WORK_BYTES / (pixels * 8 * ARRAYS_PER_FRAME)).clamp(1, 64);
        let mut evidence = Evidence {
            total_image: vec![0.0; pixels], total_response: vec![0.0; pixels], partial_image: vec![0.0; pixels], partial_response: vec![0.0; pixels],
            max_raw: vec![f64::NEG_INFINITY; pixels], min_raw: vec![f64::INFINITY; pixels], best_response: vec![f64::NEG_INFINITY; pixels],
            best_frame: vec![0; pixels], change_hits: vec![0; pixels], max_change_z: vec![0.0; pixels], single_z: vec![0.0; pixels], transitions: 0,
            single_events: Vec::new(), change_events: Vec::new(),
        };
        let mut previous: Option<(Vec<f64>, Option<Vec<f64>>)> = None;
        // One frame departing from both its neighbours changes two transitions at once: one event,
        // counted once. The transition after each pixel's latest hit.
        let mut after_hit: Vec<u32> = vec![0; pixels];
        let stopped = || cancelled.is_some_and(|cancelled| cancelled());
        for start in (0..frames).step_by(batch) {
            if stopped() { return Err(FitError::Cancelled); }
            let end = frames.min(start + batch);
            let works: Vec<FrameWork> = (start..end).into_par_iter().map(|t| self.frame(source, t)).collect::<Result<_, _>>()?;
            if stopped() { return Err(FitError::Cancelled); }
            let changes: Vec<Vec<(u32, f64)>> = (start..end).into_par_iter().filter_map(|t| {
                let after = &works[t - start];
                let before = if t > start { let w = &works[t - start - 1]; Some((w.smoothed.as_slice(), w.variance.as_deref())) }
                             else { previous.as_ref().map(|(s, v)| (s.as_slice(), v.as_deref())) };
                before.map(|before| self.transition(before, (&after.smoothed, after.variance.as_deref())))
            }).collect();
            // The sums frame after frame within the calibration's blocks; the per-pixel extremes.
            const CHUNK: usize = 4096;
            let Evidence { total_image, total_response, partial_image, partial_response, max_raw, min_raw, best_response, best_frame, .. } = &mut evidence;
            (total_image.par_chunks_mut(CHUNK), total_response.par_chunks_mut(CHUNK), partial_image.par_chunks_mut(CHUNK), partial_response.par_chunks_mut(CHUNK),
             max_raw.par_chunks_mut(CHUNK), min_raw.par_chunks_mut(CHUNK), best_response.par_chunks_mut(CHUNK), best_frame.par_chunks_mut(CHUNK))
                .into_par_iter().enumerate().for_each(|(chunk, (image, response, part_image, part_response, high, low, best, best_at))| {
                    let first = chunk * CHUNK;
                    let mut raw = vec![0.0; image.len()];
                    for t in start..end {
                        source.read(t, first, &mut raw);
                        let light = &works[t - start].response[first..first + image.len()];
                        let (opens, closes) = (t % sum_block == 0, (t + 1) % sum_block == 0 || t + 1 == frames);
                        for i in 0..image.len() {
                            if opens { part_image[i] = raw[i]; part_response[i] = light[i]; } else { part_image[i] += raw[i]; part_response[i] += light[i]; }
                            if closes { image[i] += part_image[i]; response[i] += part_response[i]; }
                            high[i] = high[i].max(raw[i]);
                            low[i] = low[i].min(raw[i]);
                            if light[i] > best[i] { best[i] = light[i]; best_at[i] = t as u32; }
                        }
                    }
                });
            for work in &works {
                for &(p, z) in &work.bright {
                    let z0 = &mut evidence.single_z[p as usize];
                    *z0 = z0.max(z);
                    if z >= EVENT_LEVEL { evidence.single_events.push((p, z)); }
                }
            }
            for (index, change) in changes.iter().enumerate() {
                let transition = (evidence.transitions + index) as u32;
                for &(p, z) in change {
                    evidence.max_change_z[p as usize] = evidence.max_change_z[p as usize].max(z);
                    if z >= self.detection_sigma {
                        if after_hit[p as usize] != transition { evidence.change_hits[p as usize] += 1; }
                        after_hit[p as usize] = transition + 1;
                    }
                    if z >= EVENT_LEVEL { evidence.change_events.push((p, z)); }
                }
            }
            evidence.transitions += changes.len();
            let last = works.into_iter().next_back().expect("a batch has a frame");
            previous = Some((last.smoothed, last.variance));
        }
        Ok(evidence)
    }
}

// ------------------------------------------------------------------ admission

/// The level an event statistic's own background tail reaches with half a false event expected
/// anywhere in the candidates' region over the whole run (`NEG_INFINITY` when the run has too few
/// events to measure a tail).
///
/// Clipped integer counts (a camera's black level reads most of the background as 0) and heavy
/// tails generally put far more events above a Gaussian bar than the robust scatter predicts: a
/// lone read-noise count is rare, but a run has millions of pixels. So the tail is measured where
/// it is: the largest events on the background (at most [`TAIL_EVENTS`], a third of all) above the
/// next one's level `u` are fitted by an exponential tail (its scale the median excess over
/// `ln 2`, which the few real spots left among them hardly move), and the bar is where that tail
/// leaves half an event. An exponential tail falls no faster than a Gaussian one, so the bar errs
/// high. The background is where the run's average shows no source, nor any place whose evidence
/// is beyond what noise could give once in [`CERTAIN`] runs (with a band-pass's reach round it):
/// spots lit in only a few frames are not in the average, and the tail is measured again without
/// them until it stops moving.
fn tail_bar(events: &[(u32, f64)], strongest: &[f64], sources: &[bool], inside: &[bool], plan: &Plan) -> f64 {
    let region = inside.iter().filter(|&&i| i).count();
    let mut masked = sources.to_vec();
    let mut bar = f64::NEG_INFINITY;
    for _ in 0..8 {
        let population = inside.iter().zip(&masked).filter(|&(&i, &m)| i && !m).count();
        let mut values: Vec<f64> = events.iter().filter(|&&(p, _)| inside[p as usize] && !masked[p as usize]).map(|&(_, z)| z).collect();
        if values.len() < 4 || population == 0 { return bar; }
        values.sort_by(|a, b| b.total_cmp(a));
        let count = TAIL_EVENTS.min(values.len() / 3).max(1);
        let level = values[count];
        let mut excess: Vec<f64> = values[..count].iter().map(|z| z - level).collect();
        let scale = median_in(&mut excess) / std::f64::consts::LN_2;
        let expected = 2.0 * count as f64 * region as f64 / population as f64;
        bar = level + scale * expected.ln();
        let certain_level = level + scale * (expected * CERTAIN).ln();
        let certain: Vec<bool> = (0..strongest.len()).map(|p| inside[p] && strongest[p] >= certain_level).collect();
        let mut next = sources.to_vec();
        if certain.iter().any(|&c| c) {
            for (n, d) in next.iter_mut().zip(dilate(&certain, plan.height, plan.width, plan.footprint)) { *n |= d; }
        }
        if next == masked { break; }
        masked = next;
    }
    bar
}

/// How high a place must stand, in each statistic.
struct Bars {
    average: Vec<f64>,
    average_z: Vec<f64>,
    average_cut: f64,
    required: u32,
    single_change_cut: f64,
    single_cut: f64,
}

/// The bars, measured on this run's own background rather than assumed.
fn bars(plan: &Plan, evidence: &Evidence, count_step: f64) -> Bars {
    let (frames, pixels, transitions) = (plan.frames, plan.pixels(), evidence.transitions);
    let d = plan.detection_sigma;
    // The average's noise, measured on the average itself where the sources are not: fixed
    // pattern and background structure survive averaging, and they are what a real picture's
    // scatter is made of; never below the rounding of the frames it averages.
    let average: Vec<f64> = evidence.total_response.iter().map(|total| total / frames as f64).collect();
    let (level, scatter, sources) = background_scatter(&average, plan.height, plan.width, plan.footprint);
    let floor = count_step / 12f64.sqrt() * filter_gain(&plan.smooth, Some(&plan.background)) / (frames as f64).sqrt();
    let noise = scatter.max(floor);
    // How often noise alone clears the neighbouring-frame change cut, counted where the sources
    // are not; never below the Gaussian two-sided tail.
    let background_pixels = sources.iter().filter(|&&s| !s).count();
    let observed_rate = if transitions > 0 && background_pixels > 0 {
        let hits: u64 = evidence.change_hits.iter().zip(&sources).filter(|&(_, &s)| !s).map(|(&h, _)| u64::from(h)).sum();
        hits as f64 / (transitions * background_pixels) as f64
    } else { 0.0 };
    let false_rate = observed_rate.max(erfc(d / SQRT_2)).max(1e-12);
    let tails = binomial_tails(transitions, false_rate);
    let required = (1..=transitions).find(|&count| pixels as f64 * tails[count] < EXPECTED_FALSE_SITES).unwrap_or(transitions.max(1)) as u32;
    let single_change_cut = if transitions == 0 { f64::INFINITY }
                            else { d.max(SQRT_2 * erfcinv(EXPECTED_FALSE_SITES / (pixels * transitions) as f64)) };
    let average_z = average.iter().map(|value| (value - level) / noise).collect();
    // One event alone: never below the family-wise Gaussian bar, nor below where the run's own tail
    // leaves half a false event.
    let inside = plan.inside();
    let single_change_cut = single_change_cut.max(tail_bar(&evidence.change_events, &evidence.max_change_z, &sources, &inside, plan));
    let single_cut = d.max(SQRT_2 * erfcinv(1.0 / (pixels * frames) as f64))
        .max(tail_bar(&evidence.single_events, &evidence.single_z, &sources, &inside, plan));
    Bars { average, average_z, required, single_change_cut, single_cut, average_cut: d.max(SQRT_2 * erfcinv(1.0 / pixels as f64)) }
}

// ------------------------------------------------------------------ placement

/// A candidate's refined centre and, when its fit measured them, its spot's widths.
#[derive(Clone, Copy)]
struct Refined {
    centre: [f64; 2],
    widths: Option<[f64; 2]>,
}

/// The spot's centre of light over its own three-pixel core, its floor taken off, when a fit will
/// not give one; bounded to the peak's own pixel.
fn core_centroid(image: &[f64], height: usize, width: usize, x: i64, y: i64) -> [f64; 2] {
    let (y0, y1) = ((y - 1).max(0) as usize, ((y + 2).min(height as i64)) as usize);
    let (x0, x1) = ((x - 1).max(0) as usize, ((x + 2).min(width as i64)) as usize);
    let patch: Vec<f64> = (y0..y1).flat_map(|row| image[row * width + x0..row * width + x1].iter().copied()).collect();
    if patch.len() < 4 || patch.iter().any(|v| !v.is_finite()) { return [x as f64, y as f64]; }
    let floor = patch.iter().fold(f64::INFINITY, |m, &v| m.min(v));
    let weights: Vec<f64> = patch.iter().map(|v| v - floor).collect();
    let total = sum_f64(&weights);
    if total <= 0.0 { return [x as f64, y as f64]; }
    let columns = x1 - x0;
    let along = |coordinate: &dyn Fn(usize) -> f64| sum_f64(&weights.iter().enumerate().map(|(i, w)| w * coordinate(i)).collect::<Vec<_>>());
    let centre_x = along(&|i| (x0 + i % columns) as f64) / total;
    let centre_y = along(&|i| (y0 + i / columns) as f64) / total;
    if (centre_x - x as f64).abs() > 1.0 || (centre_y - y as f64).abs() > 1.0 { return [x as f64, y as f64]; }
    [centre_x, centre_y]
}

/// The candidates `which` of `peaks` (integer `(x, y)`), each fitted on `image` as one group with
/// its measured neighbours (never an inferred lattice): a shared offset and widths, each centre
/// within a pixel of its candidate, each height at or above zero. Widths are measured only when
/// the fit succeeds away from their bounds; the centre only when its own height and centre are
/// away from theirs, else the core centroid.
fn refine(image: &[f64], height: usize, width: usize, peaks: &[[i64; 2]], which: &[usize], sigma: f64,
          cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<Refined>, FitError> {
    let half = 4.max((4.0 * sigma).ceil() as i64);
    let size = (2 * half + 1) as usize;
    let reach = half as f64 + 2.0 * sigma;
    let mut answers: Vec<Option<Refined>> = vec![None; which.len()];
    struct Group { slot: usize, local: Vec<usize>, own: usize, at: [i64; 2], cut: [usize; 4] }
    let mut groups = Vec::new();
    for (slot, &index) in which.iter().enumerate() {
        let [x, y] = peaks[index];
        let (x0, x1) = ((x - half).max(0) as usize, (x + half + 1).min(width as i64) as usize);
        let (y0, y1) = ((y - half).max(0) as usize, (y + half + 1).min(height as i64) as usize);
        let local: Vec<usize> = (0..peaks.len()).filter(|&k| ((peaks[k][0] - x).abs() as f64) <= reach && ((peaks[k][1] - y).abs() as f64) <= reach).collect();
        let finite = (y0..y1).all(|row| image[row * width + x0..row * width + x1].iter().all(|v| v.is_finite()));
        if (x1 - x0) * (y1 - y0) <= 3 * local.len() + 3 || !finite {
            answers[slot] = Some(Refined { centre: core_centroid(image, height, width, x, y), widths: None });
            continue;
        }
        let own = local.iter().position(|&k| k == index).expect("a candidate is its own neighbour");
        groups.push(Group { slot, local, own, at: [x, y], cut: [x0, x1, y0, y1] });
    }
    if !groups.is_empty() {
        let spots = groups.iter().map(|g| g.local.len()).max().unwrap_or(1);
        let cells = groups.len();
        let mut patches = vec![f64::NAN; cells * size * size];
        let mut origin = Vec::with_capacity(cells * 2);
        let mut centres = vec![f64::NAN; cells * spots * 2];
        for (row, group) in groups.iter().enumerate() {
            let ([x, y], [x0, x1, y0, y1]) = (group.at, group.cut);
            let (left, top) = (x - half, y - half);
            origin.extend([left as f64, top as f64]);
            for image_row in y0..y1 {
                let to = row * size * size + (image_row as i64 - top) as usize * size + (x0 as i64 - left) as usize;
                patches[to..to + (x1 - x0)].copy_from_slice(&image[image_row * width + x0..image_row * width + x1]);
            }
            for (k, &neighbour) in group.local.iter().enumerate() {
                centres[(row * spots + k) * 2] = peaks[neighbour][0] as f64;
                centres[(row * spots + k) * 2 + 1] = peaks[neighbour][1] as f64;
            }
        }
        let start = sigma.clamp(0.2, 4.0);
        let radius = [SQRT_2 * start, SQRT_2 * start];
        let radius_bounds = [SQRT_2 * 0.2, SQRT_2 * 4.0, SQRT_2 * 0.2, SQRT_2 * 4.0];
        let lower: Vec<f64> = centres.iter().map(|c| c - 1.0).collect();
        let upper: Vec<f64> = centres.iter().map(|c| c + 1.0).collect();
        let positive = [0.0, f64::INFINITY];
        let inputs = SpotGroupInputs { radius: Some(&radius), radius_bounds: Some(&radius_bounds), center_lower: Some(&lower), center_upper: Some(&upper),
                                       amplitude_bounds: Some(&positive), amplitudes: None };
        let fits = fit_spot_patches(&patches, [cells, size, size], Some(&origin), &centres, spots, inputs, cancelled)?;
        for (row, group) in groups.iter().enumerate() {
            let fitted = fits.success[row] && fits.shared[row][0].is_finite();
            // A duplicate's centre can hit its anchor bound while the shared local PSF is still
            // measured well; that width is kept.
            let widths = [fits.shared[row][1] / SQRT_2, fits.shared[row][2] / SQRT_2];
            let widths_free = !(fits.shared_at_bound[row][1] || fits.shared_at_bound[row][2]);
            let widths = (fitted && widths.iter().all(|w| w.is_finite()) && widths_free).then_some(widths);
            let own = fits.spots[row][group.own];
            let free = !fits.spot_at_bound[row][group.own][0] && !(fits.spot_at_bound[row][group.own][1] || fits.spot_at_bound[row][group.own][2]);
            let centre = if fitted && own[1].is_finite() && own[2].is_finite() && free { [own[1], own[2]] }
                         else { core_centroid(image, height, width, group.at[0], group.at[1]) };
            answers[group.slot] = Some(Refined { centre, widths });
        }
    }
    Ok(answers.into_iter().map(|answer| answer.expect("every candidate answered")).collect())
}

/// Where the spots of `source` are ([module docs](self)), strongest evidence first.
pub fn find_spots(source: &dyn FrameSource, options: &FinderOptions, cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<FoundSpots, FitError> {
    options.check()?;
    let shape = source.shape();
    if shape.contains(&0) { return Err(FitError::value("spot finder: frames must be a non-empty stack of 2-D images")); }
    let plan = Plan::new(shape, options);
    let (height, width) = (plan.height, plan.width);
    let evidence = plan.evidence(source, cancelled)?;
    if cancelled.is_some_and(|cancelled| cancelled()) { return Err(FitError::Cancelled); }
    let bars = bars(&plan, &evidence, options.count_step);

    let margin = plan.margin;
    let persistent = local_maxima(&bars.average, height, width);
    let strength = |p: usize| evidence.max_change_z[p].max(bars.average_z[p]).max(evidence.single_z[p]);
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    if 2 * margin < height.min(width) {
        for row in margin..height - margin {
            for column in margin..width - margin {
                let p = row * width + column;
                let changed = evidence.change_hits[p] >= bars.required || evidence.max_change_z[p] >= bars.single_change_cut;
                let averaged = persistent[p] && bars.average_z[p] >= bars.average_cut;
                let single = evidence.single_z[p] >= bars.single_cut;
                if changed || averaged || single { candidates.push((row, column)); }
            }
        }
    }
    candidates.sort_by(|a, b| strength(b.0 * width + b.1).total_cmp(&strength(a.0 * width + a.1)).then(a.cmp(b)));

    // Each candidate is refined on the image it is plainest in: the run's average when it stands
    // out there at least as far as in its brightest frame, else the maximum-minus-minimum image.
    let span: Vec<f64> = evidence.max_raw.iter().zip(&evidence.min_raw).map(|(high, low)| high - low).collect();
    let average_image: Vec<f64> = evidence.total_image.iter().map(|total| total / plan.frames as f64).collect();
    let on_average = |p: usize| bars.average_z[p] >= evidence.single_z[p];

    // A candidate is fitted from the maximum of the light it lies on. A change or a single frame
    // can peak on a spot's flank (a pixel or two from its centre), and a fit held within a pixel
    // of that place could not reach the centre the merge rule compares: so each candidate walks
    // uphill on its refinement image, smoothed as the evidence was, to its local maximum. A spot
    // of its own is its own maximum and stays; a walk that has not ended within a patch's reach
    // is on no spot's flank and keeps its own pixel.
    let smoothed_average = gaussian(&average_image, height, width, &plan.smooth);
    let smoothed_span = gaussian(&span, height, width, &plan.smooth);
    let reach = 4.max((4.0 * options.spot_sigma).ceil() as usize);
    let uphill = |p: usize| -> usize {
        let image = if on_average(p) { &smoothed_average } else { &smoothed_span };
        let mut at = p;
        for _ in 0..=reach {
            let (row, column) = (at / width, at % width);
            let mut best = at;
            for r in row.saturating_sub(1)..(row + 2).min(height) {
                for c in column.saturating_sub(1)..(column + 2).min(width) {
                    let q = r * width + c;
                    if image[q] > image[best] { best = q; }
                }
            }
            if best == at { return at; }
            at = best;
        }
        p
    };

    // A pixel within one of a kept candidate is that candidate. Each place keeps the pixel its
    // evidence was found at, and is fitted round its anchor.
    #[derive(Clone, Copy)]
    struct Place { anchor: [i64; 2], source: usize }
    let mut places: Vec<Place> = Vec::new();
    let mut covered = std::collections::HashSet::new();
    for &(row, column) in &candidates {
        let source = row * width + column;
        let at = uphill(source);
        let (row, column) = ((at / width) as i64, (at % width) as i64);
        if !covered.contains(&(row, column)) {
            places.push(Place { anchor: [column, row], source });
            for dy in -1..=1 { for dx in -1..=1 { covered.insert((row + dy, column + dx)); } }
        }
    }

    let mut fitted: Vec<Refined>;
    loop {
        if cancelled.is_some_and(|cancelled| cancelled()) { return Err(FitError::Cancelled); }
        let xy: Vec<[i64; 2]> = places.iter().map(|place| place.anchor).collect();
        let (averaged, spanned): (Vec<usize>, Vec<usize>) = (0..places.len()).partition(|&k| on_average(places[k].source));
        let mut answers: Vec<Option<Refined>> = vec![None; places.len()];
        for (image, which) in [(&average_image, &averaged), (&span, &spanned)] {
            if which.is_empty() { continue; }
            for (&k, answer) in which.iter().zip(refine(image, height, width, &xy, which, options.spot_sigma, cancelled)?) { answers[k] = Some(answer); }
        }
        fitted = answers.into_iter().map(|answer| answer.expect("every place refined")).collect();
        // Compared with kept representatives whose core was measured, never with a suppressed
        // neighbour: proximity must not chain across distinct spots.
        let mut kept = Vec::new();
        let mut cores: Vec<([f64; 2], [f64; 2])> = Vec::new();
        for (index, refined) in fitted.iter().enumerate() {
            let inside = cores.iter().any(|(centre, widths)| {
                let (dx, dy) = ((refined.centre[0] - centre[0]) / widths[0], (refined.centre[1] - centre[1]) / widths[1]);
                dx * dx + dy * dy < 1.0
            });
            if inside { continue; }
            kept.push(index);
            if let Some(widths) = refined.widths { cores.push((refined.centre, widths)); }
        }
        if kept.len() == places.len() { break; }
        places = kept.iter().map(|&k| places[k]).collect();
    }
    let mut found = FoundSpots::default();
    for (place, refined) in places.iter().zip(&fitted) {
        found.centers.push(refined.centre);
        found.sigmas.push(refined.widths.unwrap_or([f64::NAN; 2]));
        found.quality.push(strength(place.source));
        found.brightest_frame.push(evidence.best_frame[place.source] as usize);
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noise, about N(0, 1).
    fn noise(state: &mut u64) -> f64 {
        (0..12).map(|_| {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*state >> 40) as f64 / (1u64 << 24) as f64
        }).sum::<f64>() - 6.0
    }

    /// `flux` of a Gaussian spot of `sigma` at `(x, y)`, each pixel its centre's value (enough here).
    fn spot(image: &mut [f64], width: usize, (x, y): (f64, f64), sigma: f64, flux: f64) {
        let height = image.len() / width;
        for row in 0..height {
            for column in 0..width {
                let r2 = (column as f64 - x).powi(2) + (row as f64 - y).powi(2);
                image[row * width + column] += flux / (std::f64::consts::TAU * sigma * sigma) * (-0.5 * r2 / (sigma * sigma)).exp();
            }
        }
    }

    fn options(step: f64) -> FinderOptions {
        FinderOptions { spot_sigma: 1.2, detection_sigma: 5.0, measurement_radius: 0, electrons_per_count: None, count_step: step }
    }

    /// Mono8 frames `(frames, 48, 64)`: read noise `read` about `level` counts, rounded and clipped at 0 and 255.
    fn mono8(frames: usize, level: f64, read: f64, lit: &dyn Fn(usize, &mut [f64])) -> Vec<u8> {
        let (height, width) = (48, 64);
        let mut state = 3;
        let mut stack = Vec::with_capacity(frames * height * width);
        for t in 0..frames {
            let mut image = vec![level; height * width];
            lit(t, &mut image);
            stack.extend(image.iter().map(|v| (v + read * noise(&mut state)).round().clamp(0.0, 255.0) as u8));
        }
        stack
    }

    #[test]
    fn scipy_filters_and_numpy_statistics_are_reproduced() {
        // gaussian_filter(delta, 1.0): the kernel's own taps, normalised.
        let kernel = gaussian_kernel(1.0);
        assert_eq!(kernel.len(), 9);
        assert!((kernel.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        let mut delta = vec![0.0; 21 * 21];
        delta[10 * 21 + 10] = 1.0;
        let smoothed = gaussian(&delta, 21, 21, &kernel);
        assert!((smoothed[10 * 21 + 10] - kernel[4] * kernel[4]).abs() < 1e-17);
        // Reflect: index -1 is 0, the line repeats with period 2n.
        assert_eq!([reflect(-1, 4), reflect(-4, 4), reflect(-5, 4), reflect(-9, 4), reflect(4, 4), reflect(8, 4)], [0, 3, 3, 0, 3, 0]);
        // The running mean of a constant line is that constant; at the edges `nearest` holds the end value.
        let line: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let mean = uniform_x(&line, 1, 10, 3);
        assert_eq!(mean[0], (0.0 + 0.0 + 1.0) / 3.0);
        assert!((mean[5] - 5.0).abs() < 1e-15 && (mean[9] - (8.0 + 9.0 + 9.0) / 3.0).abs() < 1e-14);
        // np.median and np.quantile(.., 0.25).
        assert_eq!(median(&[3.0, 1.0, 2.0, 10.0]), 2.5);
        assert_eq!(lower_quartile_in(&mut [4.0, 1.0, 3.0, 2.0]), 1.75);
        assert_eq!(lower_quartile_in(&mut [5.0, 1.0, 3.0, 2.0, 4.0, 6.0]), 2.25);
        // erfcinv inverts erfc; the binomial tail sums to one at k = 0.
        for y in [1.0, 0.3, 1e-3, 1e-9, 1e-14] { assert!((erfc(erfcinv(y)) / y - 1.0).abs() < 1e-12, "{y}"); }
        let tails = binomial_tails(40, 0.01);
        assert!((tails[0] - 1.0).abs() < 1e-12 && tails[41] == 0.0 && tails[2] < tails[1]);
    }

    #[test]
    fn a_spot_lit_in_a_few_frames_is_found_once_and_noise_alone_is_nothing() {
        // Two steady spots and one lit only in frames 30..36 of 120, on a black-level-clipped Mono8 stack.
        let lit = |t: usize, image: &mut [f64]| {
            spot(image, 64, (20.3, 15.6), 1.2, 900.0);
            spot(image, 64, (44.8, 30.2), 1.3, 600.0);
            if (30..36).contains(&t) { spot(image, 64, (31.4, 24.7), 1.2, 160.0); }
        };
        let stack = mono8(120, -1.0, 1.5, &lit);
        let found = find_spots(&Stack::new(&stack, [120, 48, 64]).unwrap(), &options(1.0), None).unwrap();
        assert_eq!(found.centers.len(), 3, "{found:?}");
        for truth in [[20.3, 15.6], [44.8, 30.2], [31.4, 24.7]] {
            let near = found.centers.iter().filter(|c| (c[0] - truth[0]).hypot(c[1] - truth[1]) < 0.5).count();
            assert_eq!(near, 1, "{truth:?}: {found:?}");
        }
        let brief = found.centers.iter().position(|c| (c[0] - 31.4).hypot(c[1] - 24.7) < 0.5).unwrap();
        assert!((30..36).contains(&found.brightest_frame[brief]), "{found:?}");

        // The same noise and nothing else: no site.
        let empty = mono8(120, -1.0, 1.5, &|_, _| {});
        let none = find_spots(&Stack::new(&empty, [120, 48, 64]).unwrap(), &options(1.0), None).unwrap();
        assert!(none.centers.is_empty(), "{none:?}");
        // A camera whose read noise is below a count reads about 95 % of its pixels as 0 (the rest
        // as 1): the rounding bounds its scatter, and its stray counts are no site.
        let quiet = mono8(120, 0.0, 0.3, &|_, _| {});
        assert!(quiet.iter().filter(|&&v| v == 0).count() * 100 > 94 * quiet.len());
        let none = find_spots(&Stack::new(&quiet, [120, 48, 64]).unwrap(), &options(1.0), None).unwrap();
        assert!(none.centers.is_empty(), "{none:?}");
    }

    /// A lattice of traps loading at random, `(frames, height, width)` rounded to whole counts:
    /// `grid` sites `pitch` apart from `origin`, each with its own flux in `flux * [0.4, 1)`,
    /// loaded in a frame with probability `fill`, over `level` with read noise `read`.
    fn lattice(frames: usize, [height, width]: [usize; 2], origin: [f64; 2], pitch: f64, grid: [usize; 2], sigma: f64,
               flux: f64, fill: f64, level: f64, read: f64) -> (Vec<f64>, Vec<[f64; 2]>) {
        let mut state = 11u64;
        let mut uniform = |state: &mut u64| { *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*state >> 11) as f64 / (1u64 << 53) as f64 };
        let sites: Vec<[f64; 2]> = (0..grid[1]).flat_map(|j| (0..grid[0]).map(move |i| [origin[0] + i as f64 * pitch, origin[1] + j as f64 * pitch])).collect();
        let fluxes: Vec<f64> = sites.iter().map(|_| flux * (0.4 + 0.6 * uniform(&mut state))).collect();
        let mut stack = Vec::with_capacity(frames * height * width);
        for _ in 0..frames {
            let mut image = vec![level; height * width];
            for (site, &f) in sites.iter().zip(&fluxes) {
                if uniform(&mut state) < fill { spot(&mut image, width, (site[0], site[1]), sigma, f); }
            }
            stack.extend(image.iter().map(|v| (v + read * noise(&mut state)).round().max(0.0)));
        }
        (stack, sites)
    }

    /// Sites found within half a pixel of a true site, sites near none, and true sites found twice.
    fn score(found: &FoundSpots, truth: &[[f64; 2]]) -> (usize, usize, usize) {
        let near = |a: &[f64; 2], b: &[f64; 2], r: f64| (a[0] - b[0]).hypot(a[1] - b[1]) < r;
        let hit = truth.iter().filter(|t| found.centers.iter().any(|c| near(c, t, 0.5))).count();
        let false_sites = found.centers.iter().filter(|c| !truth.iter().any(|t| near(c, t, 0.5))).count();
        let twice = truth.iter().filter(|t| found.centers.iter().filter(|c| near(c, t, 1.0)).count() > 1).count();
        (hit, false_sites, twice)
    }

    #[test]
    fn a_dense_lattice_and_one_at_the_border_are_found_site_by_site() {
        // Five pixels apart at a width of 1.1: every trap its own site, none twice, none false.
        let (stack, truth) = lattice(200, [56, 56], [6.0, 6.0], 5.0, [9, 9], 1.1, 300.0, 0.5, 12.0, 2.0);
        let options = FinderOptions { spot_sigma: 1.1, detection_sigma: 6.0, measurement_radius: 2, electrons_per_count: None, count_step: 1.0 };
        let found = find_spots(&Stack::new(&stack, [200, 56, 56]).unwrap(), &options, None).unwrap();
        let (hit, false_sites, twice) = score(&found, &truth);
        eprintln!("dense 9x9 pitch 5: {} sites, {hit}/81 found, {false_sites} false, {twice} twice", found.centers.len());
        assert_eq!((hit, false_sites, twice), (81, 0, 0));
        // Dim traps up to the border: none false, none twice, none inside the caller's box.
        let (stack, truth) = lattice(120, [48, 56], [3.0, 4.0], 7.0, [8, 7], 1.1, 500.0, 0.5, 200.0, 4.0);
        let options = FinderOptions { spot_sigma: 1.1, detection_sigma: 6.0, measurement_radius: 5, electrons_per_count: None, count_step: 1.0 };
        let found = find_spots(&Stack::new(&stack, [120, 48, 56]).unwrap(), &options, None).unwrap();
        let (hit, false_sites, twice) = score(&found, &truth);
        let inside = truth.iter().filter(|t| (5.0..=50.0).contains(&t[0]) && (5.0..=42.0).contains(&t[1])).count();
        eprintln!("border 8x7 pitch 7: {} sites, {hit}/{inside} inside the box found, {false_sites} false, {twice} twice", found.centers.len());
        assert_eq!((false_sites, twice), (0, 0));
        assert!(hit * 10 >= inside * 8, "{hit} of {inside}");
    }

    #[test]
    fn a_stop_ends_the_search_and_bad_input_is_refused() {
        let stack = mono8(8, 2.0, 1.0, &|_, _| {});
        let source = Stack::new(&stack, [8, 48, 64]).unwrap();
        let stopped = || true;
        assert!(matches!(find_spots(&source, &options(1.0), Some(&stopped)), Err(FitError::Cancelled)));
        assert!(find_spots(&source, &FinderOptions { spot_sigma: 0.0, ..options(1.0) }, None).is_err());
        assert!(find_spots(&source, &FinderOptions { count_step: -1.0, ..options(1.0) }, None).is_err());
        assert!(Stack::new(&stack, [9, 48, 64]).is_err());
        let nan = vec![f64::NAN; 2 * 16 * 16];
        assert!(find_spots(&Stack::new(&nan, [2, 16, 16]).unwrap(), &options(0.0), None).is_err());
    }
}
