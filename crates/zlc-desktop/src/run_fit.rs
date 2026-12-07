//! `run.fit` (PLUGIN_PROTOCOL §5): a run's independent fits of many series over one
//! axis, or of many image patches, by the engine a panel's fit uses, with
//! `FitRequest`'s defaults; and the catalogue of series models it takes (`fit_models`).
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use serde_json::{Value, json};
use zlc_plot::fit::models::Axes;
use zlc_plot::fit::prepare::spot_moments;
use zlc_plot::fit::spec::gaussian_spots;
use zlc_plot::fit::spots::fit_spot_groups;
use zlc_plot::fit::{builtin_fit_models, CellData, CellOutcome, FitCell, FitEngine, FitError, FitModelSpec, FitOptions, FitRequest, FitTarget,
                    RegularImageFitInput, Samples, UnitRelation};
use zlc_plot::session::real_values;
use zlc_plugin_host::wire::Array;
use zlc_plugin_host::{CallError, ErrorKind, Lent};

static ENGINE: LazyLock<FitEngine> = LazyLock::new(FitEngine::default);

/// A model fitted over one series axis: what `run.fit` takes.
fn fits_a_series(model: &FitModelSpec) -> bool { model.targets.contains(&FitTarget::Series) && model.independent_arity == 1 }

/// A model the engine fits over a regular image: what `run.fit`'s `images` take.
fn fits_an_image(model: &FitModelSpec) -> bool { model.spot_layout().is_some() }

/// `fit_models`: the models `run.fit` takes.
pub fn fit_models() -> Value {
    let models: Vec<Value> = builtin_fit_models().iter().filter(|model| fits_a_series(model)).map(|model| json!({
        "id": model.model_id, "label": model.display_name,
        "parameters": model.parameters.iter().map(|parameter| json!({"name": parameter.name, "unit_relation": parameter.unit_relation.value()})).collect::<Vec<_>>()
    })).collect();
    json!({"models": models})
}

/// What a batch answers, a row per cell. A cell that could not be fitted has NaN
/// values and errors, `success` false and its reason in `messages`; a parameter the
/// data do not determine has a NaN error in a successful cell.
#[derive(Debug, Clone)]
pub struct FitAnswer {
    pub parameters: Vec<String>,
    pub values: Vec<Vec<f64>>,
    pub errors: Vec<Vec<f64>>,
    pub success: Vec<bool>,
    pub reduced_chi_square: Vec<f64>,
    pub messages: Vec<String>,
}

impl FitAnswer {
    /// The reply; a number JSON cannot write (NaN) is null.
    fn to_json(&self) -> Value {
        json!({"parameters": self.parameters, "values": self.values, "errors": self.errors, "success": self.success,
               "reduced_chi_square": self.reduced_chi_square, "messages": self.messages})
    }
}

fn reals(array: &Array, name: &str) -> Result<Vec<f64>, FitError> {
    real_values(&array.values).ok_or_else(|| FitError::value(format!("run.fit: {name} must be real")))
}

/// The values of a `(cells, columns)` array, row after row.
fn rows(array: &Array, name: &str, cells: usize, columns: usize) -> Result<Vec<f64>, FitError> {
    if array.shape != [cells, columns] {
        return Err(FitError::value(format!("run.fit: {name} has shape {:?}, not {:?}", array.shape, [cells, columns])));
    }
    reals(array, name)
}

/// What a batch fits beside `y`: each point's `sigma` and its degrees of freedom
/// `sigma_dof` as a panel's fit has them, or the Bernoulli `trials` behind each
/// proportion `y` (fitted by the binomial likelihood), all `(cells, n)`; warm starts
/// `warm` `(cells, parameters)`, a row with a non-finite value being none for its cell.
#[derive(Default, Clone, Copy)]
pub struct FitInputs<'a> {
    pub sigma: Option<&'a Array>,
    pub sigma_dof: Option<&'a Array>,
    pub trials: Option<&'a Array>,
    pub warm: Option<&'a Array>,
}

/// The batch `y` `(cells, n)` over `x` `(n)` with its `inputs`.  One cell's failure is
/// that cell's: only a bad request or `Cancelled` fails the call.
pub fn fit_answer(engine: &FitEngine, model_id: &str, x: &Array, y: &Array, inputs: FitInputs, cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<FitAnswer, FitError> {
    let model = engine.registry.get(model_id).map_err(|error| FitError::value(error.0))?;
    if !fits_a_series(&model) { return Err(FitError::value(format!("run.fit: {model_id} does not fit a series"))); }
    let [points] = x.shape[..] else { return Err(FitError::value(format!("run.fit: x has shape {:?}, not one axis", x.shape))) };
    let [cells, _] = y.shape[..] else { return Err(FitError::value(format!("run.fit: y has shape {:?}, not (cells, {points})", y.shape))) };
    let count = model.parameters.len();
    let coordinates: Arc<[f64]> = reals(x, "x")?.into();
    let observations = rows(y, "y", cells, points)?;
    let sigma = inputs.sigma.map(|sigma| rows(sigma, "sigma", cells, points)).transpose()?;
    let sigma_dof = inputs.sigma_dof.map(|dof| rows(dof, "sigma_dof", cells, points)).transpose()?;
    let trials = inputs.trials.map(|trials| rows(trials, "trials", cells, points)).transpose()?;
    let warm = inputs.warm.map(|warm| rows(warm, "warm", cells, count)).transpose()?;
    let row = |values: &[f64], width: usize, cell: usize| values[cell * width..(cell + 1) * width].to_vec();
    let batch: Vec<FitCell> = (0..cells).map(|cell| FitCell {
        data: CellData::Points { coordinates: vec![coordinates.clone()], observations: Some(row(&observations, points, cell).into()) },
        sigma: sigma.as_ref().map(|sigma| row(sigma, points, cell).into()),
        sigma_dof: sigma_dof.as_ref().map(|dof| row(dof, points, cell).into()),
        trials: trials.as_ref().map(|trials| row(trials, points, cell).into()), selected_indices: None, data_revision: 0,
        warm_start: warm.as_ref().map(|warm| row(warm, count, cell)).filter(|start| start.iter().all(|value| value.is_finite())),
    }).collect();
    solved(engine, &model, &batch, cancelled)
}

/// The batch's answer, a row per cell: one cell's failure is that cell's.
fn solved(engine: &FitEngine, model: &Arc<FitModelSpec>, batch: &[FitCell], cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<FitAnswer, FitError> {
    let (cells, count) = (batch.len(), model.parameters.len());
    let outcomes: Vec<CellOutcome> = if batch.is_empty() { Vec::new() } else {
        let request = FitRequest { cancelled, ..FitRequest::default() };
        match engine.fit_batch(model, batch, &request) {
            Ok(outcomes) => outcomes,
            Err(FitError::Cancelled) => return Err(FitError::Cancelled),
            Err(error) => vec![Err(error.failure_text()); cells],
        }
    };
    let mut answer = FitAnswer { parameters: model.parameters.iter().map(|parameter| parameter.name.clone()).collect(),
        values: Vec::with_capacity(cells), errors: Vec::with_capacity(cells), success: Vec::with_capacity(cells),
        reduced_chi_square: Vec::with_capacity(cells), messages: Vec::with_capacity(cells) };
    for outcome in outcomes {
        match outcome {
            Ok(result) => {
                answer.values.push(result.parameter_values);
                answer.errors.push(result.standard_errors);
                answer.success.push(result.success);
                answer.reduced_chi_square.push(result.reduced_chi_square);
                answer.messages.push(result.message);
            }
            Err(message) => {
                answer.values.push(vec![f64::NAN; count]);
                answer.errors.push(vec![f64::NAN; count]);
                answer.success.push(false);
                answer.reduced_chi_square.push(f64::NAN);
                answer.messages.push(message);
            }
        }
    }
    Ok(answer)
}

/// The batch of patches `images` `(cells, height, width)` by an image model. Pixel
/// `(row, column)` of a patch sits at `origin[cell] + (column, row)` (`origin` `(cells, 2)`,
/// x then y; null: at `(column, row)`); a non-finite pixel is outside its patch, so
/// patches cut at a frame's edge are padded with NaN. `warm` `(cells, parameters)` is in
/// the frame's coordinates, as the answer is: the parameters that are positions on an
/// axis (`center_x`, `center_y`) move by the origin, the others do not. The patches
/// share their pixel grid, so the engine solves them as one group.
pub fn image_answer(engine: &FitEngine, model_id: &str, images: &Array, origin: Option<&Array>, warm: Option<&Array>,
                    cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<FitAnswer, FitError> {
    let model = engine.registry.get(model_id).map_err(|error| FitError::value(error.0))?;
    if !fits_an_image(&model) { return Err(FitError::value(format!("run.fit: {model_id} does not fit an image"))); }
    let [cells, height, width] = images.shape[..] else {
        return Err(FitError::value(format!("run.fit: images has shape {:?}, not (cells, height, width)", images.shape)))
    };
    if height == 0 || width == 0 { return Err(FitError::value("run.fit: an image patch cannot be empty")); }
    let count = model.parameters.len();
    let pixels = reals(images, "images")?;
    let origin = origin.map(|origin| rows(origin, "origin", cells, 2)).transpose()?;
    if origin.as_ref().is_some_and(|origin| origin.iter().any(|value| !value.is_finite())) {
        return Err(FitError::value("run.fit: origin must be finite"));
    }
    let warm = warm.map(|warm| rows(warm, "warm", cells, count)).transpose()?;
    // Which axis each parameter is a position on: those an origin moves.
    let axis: Vec<Option<usize>> = model.parameters.iter().map(|parameter| match (parameter.affine_point, parameter.unit_relation) {
        (true, UnitRelation::Axis0) => Some(0), (true, UnitRelation::Axis1) => Some(1), _ => None }).collect();
    let at = |cell: usize| origin.as_ref().map_or([0.0, 0.0], |origin| [origin[2 * cell], origin[2 * cell + 1]]);
    let (x, y): (Arc<[f64]>, Arc<[f64]>) = ((0..width).map(|column| column as f64).collect(), (0..height).map(|row| row as f64).collect());
    let area = height * width;
    let batch: Vec<FitCell> = (0..cells).map(|cell| {
        let patch = &pixels[cell * area..(cell + 1) * area];
        let valid_mask = patch.iter().any(|value| !value.is_finite()).then(|| patch.iter().map(|value| value.is_finite()).collect());
        let mut fitted = FitCell::image(RegularImageFitInput { x: x.clone(), y: y.clone(), observations: Samples::F64(patch.into()),
                                                                valid_mask, selected_indices: None });
        let shift = at(cell);
        fitted.warm_start = warm.as_ref().map(|warm| warm[cell * count..(cell + 1) * count].iter().zip(&axis)
            .map(|(value, axis)| axis.map_or(*value, |axis| value - shift[axis])).collect::<Vec<f64>>())
            .filter(|start| start.iter().all(|value| value.is_finite()));
        fitted
    }).collect();
    let mut answer = solved(engine, &model, &batch, cancelled)?;
    for (cell, values) in answer.values.iter_mut().enumerate() {
        let shift = at(cell);
        for (value, axis) in values.iter_mut().zip(&axis) {
            if let Some(axis) = axis { *value += shift[*axis]; }
        }
    }
    Ok(answer)
}

/// What a batch of spot groups fits beside its `images` `(cells, height, width)` and their
/// `origin`: `centers` `(cells, spots, 2)`, each spot's start `(x, y)` in the frame's coordinates
/// (a row of NaN pads a cell with fewer spots); and optionally `amplitudes` `(cells, spots)`,
/// each spot's starting height; `radius` `(2)`, the starting 1/e radii `(R_x, R_y)`;
/// `center_lower` and `center_upper` `(cells, spots, 2)`, each centre's bounds in the frame's
/// coordinates; `radius_bounds` `(2, 2)`, `[[R_x low, high], [R_y low, high]]`; and
/// `amplitude_bounds` `(2)`. A NaN bound is the engine's own.
#[derive(Default, Clone, Copy)]
pub struct SpotInputs<'a> {
    pub amplitudes: Option<&'a Array>,
    pub radius: Option<&'a Array>,
    pub center_lower: Option<&'a Array>,
    pub center_upper: Option<&'a Array>,
    pub radius_bounds: Option<&'a Array>,
    pub amplitude_bounds: Option<&'a Array>,
}

/// What a batch of spot groups answers, a row per cell: the shared `[offset, radius_x,
/// radius_y]` and each spot's `[amplitude, center_x, center_y]` (centres in the frame's
/// coordinates), their standard errors, and whether the solve left each on a bound. A cell that
/// could not be fitted is NaN, `success` false and its reason in `messages`; a padding spot is NaN.
#[derive(Debug, Clone, Default)]
pub struct SpotsAnswer {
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

impl SpotsAnswer {
    /// The reply, each parameter by name; a number JSON cannot write (NaN) is null.
    fn to_json(&self) -> Value {
        let named = |shared: &dyn Fn(usize) -> Value, spot: &dyn Fn(usize) -> Value| {
            let mut map = serde_json::Map::new();
            for (index, name) in ["offset", "radius_x", "radius_y"].iter().enumerate() { map.insert((*name).into(), shared(index)); }
            for (index, name) in ["amplitude", "center_x", "center_y"].iter().enumerate() { map.insert((*name).into(), spot(index)); }
            Value::Object(map)
        };
        let values = named(&|i| json!(self.shared.iter().map(|row| row[i]).collect::<Vec<_>>()), &|i| json!(self.spots.iter().map(|cell| cell.iter().map(|row| row[i]).collect::<Vec<_>>()).collect::<Vec<_>>()));
        let errors = named(&|i| json!(self.shared_errors.iter().map(|row| row[i]).collect::<Vec<_>>()), &|i| json!(self.spot_errors.iter().map(|cell| cell.iter().map(|row| row[i]).collect::<Vec<_>>()).collect::<Vec<_>>()));
        let at_bound = named(&|i| json!(self.shared_at_bound.iter().map(|row| row[i]).collect::<Vec<_>>()), &|i| json!(self.spot_at_bound.iter().map(|cell| cell.iter().map(|row| row[i]).collect::<Vec<_>>()).collect::<Vec<_>>()));
        json!({"values": values, "errors": errors, "at_bound": at_bound, "success": self.success, "reduced_chi_square": self.reduced_chi_square, "messages": self.messages})
    }
}

/// The values of an array of exactly `shape`.
fn shaped(array: &Array, name: &str, shape: &[usize]) -> Result<Vec<f64>, FitError> {
    if array.shape != shape {
        return Err(FitError::value(format!("run.fit: {name} has shape {:?}, not {:?}", array.shape, shape)));
    }
    reals(array, name)
}

/// The middle of the finite values (NaN without one).
fn median(values: &[f64]) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|value| value.is_finite()).collect();
    if finite.is_empty() { return f64::NAN; }
    finite.sort_by(f64::total_cmp);
    let middle = finite.len() / 2;
    if finite.len() % 2 == 1 { finite[middle] } else { 0.5 * (finite[middle - 1] + finite[middle]) }
}

/// The batch of `images` `(cells, height, width)` (pixel `(row, column)` at `origin[cell] +
/// (column, row)`, NaN outside a patch), each a group of Gaussian spots that share an offset and
/// their widths, fitted together from `centers` and `inputs` ([`SpotInputs`]). Cells with as many
/// spots fit as one batch; a cell's offset starts at its median, a missing height at its pixel's
/// light above that, missing radii at the patch's moments.
pub fn spots_answer(images: &Array, origin: Option<&Array>, centers: &Array, inputs: SpotInputs, cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<SpotsAnswer, FitError> {
    let [cells, height, width] = images.shape[..] else {
        return Err(FitError::value(format!("run.fit: images has shape {:?}, not (cells, height, width)", images.shape)))
    };
    if height == 0 || width == 0 { return Err(FitError::value("run.fit: an image patch cannot be empty")); }
    let [_, spots, _] = centers.shape[..] else { return Err(FitError::value(format!("run.fit: centers has shape {:?}, not (cells, spots, 2)", centers.shape))) };
    let centre = shaped(centers, "centers", &[cells, spots, 2])?;
    let pixels = reals(images, "images")?;
    let origin = origin.map(|origin| rows(origin, "origin", cells, 2)).transpose()?;
    if origin.as_ref().is_some_and(|origin| origin.iter().any(|value| !value.is_finite())) {
        return Err(FitError::value("run.fit: origin must be finite"));
    }
    let amplitudes = inputs.amplitudes.map(|a| shaped(a, "amplitudes", &[cells, spots])).transpose()?;
    let radius = inputs.radius.map(|r| shaped(r, "radius", &[2])).transpose()?;
    if radius.as_ref().is_some_and(|r| r.iter().any(|value| !(*value > 0.0 && value.is_finite()))) {
        return Err(FitError::value("run.fit: radius must be positive and finite"));
    }
    let center_lower = inputs.center_lower.map(|c| shaped(c, "center_lower", &[cells, spots, 2])).transpose()?;
    let center_upper = inputs.center_upper.map(|c| shaped(c, "center_upper", &[cells, spots, 2])).transpose()?;
    let radius_bounds = inputs.radius_bounds.map(|r| shaped(r, "radius_bounds", &[2, 2])).transpose()?;
    let amplitude_bounds = inputs.amplitude_bounds.map(|a| shaped(a, "amplitude_bounds", &[2])).transpose()?;
    let at = |cell: usize| origin.as_ref().map_or([0.0, 0.0], |origin| [origin[2 * cell], origin[2 * cell + 1]]);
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
    let mut answer = SpotsAnswer {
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
        let model = gaussian_spots(count);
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
            let offset = median(patch);
            let radii = match &radius {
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
            if let Some(r) = &radius_bounds { (lower[1], upper[1], lower[2], upper[2]) = (r[0], r[1], r[2], r[3]); }
            for (k, &spot) in present[cell].iter().enumerate() {
                let at_spot = (cell * spots + spot) * 2;
                let (cx, cy) = (centre[at_spot] - shift[0], centre[at_spot + 1] - shift[1]);
                let height_at = || {
                    let (column, row) = (cx.round().clamp(0.0, (width - 1) as f64) as usize, cy.round().clamp(0.0, (height - 1) as f64) as usize);
                    let value = patch[row * width + column];
                    if value.is_finite() { value - offset } else { patch.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max) - offset }
                };
                let amplitude = amplitudes.as_ref().map_or(f64::NAN, |a| a[cell * spots + spot]);
                seed.extend([if amplitude.is_finite() { amplitude } else { height_at() }, cx, cy]);
                if let Some(a) = &amplitude_bounds { (lower[3 + 3 * k], upper[3 + 3 * k]) = (a[0], a[1]); }
                for axis in 0..2 {
                    if let Some(c) = &center_lower { lower[4 + 3 * k + axis] = c[at_spot + axis] - shift[axis]; }
                    if let Some(c) = &center_upper { upper[4 + 3 * k + axis] = c[at_spot + axis] - shift[axis]; }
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

/// One `run.fit` request, its arrays read by `array`: a series batch `{model, x, y, sigma,
/// sigma_dof, trials, warm}`, an image batch `{model, images, origin, warm}`, or a batch of spot
/// groups `{images, origin, centers, amplitudes, radius, center_lower, center_upper,
/// radius_bounds, amplitude_bounds}`.
fn respond(params: &Value, array: &dyn Fn(&Value) -> Result<Array, String>, cancelled: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Value, FitError> {
    let read = |field: &str| array(&params[field]).map_err(FitError::value);
    let optional = |field: &str| (!params[field].is_null()).then(|| read(field)).transpose();
    let model = params["model"].as_str().unwrap_or("");
    if !params["centers"].is_null() {
        let (origin, centers) = (optional("origin")?, read("centers")?);
        let (amplitudes, radius, center_lower, center_upper) = (optional("amplitudes")?, optional("radius")?, optional("center_lower")?, optional("center_upper")?);
        let (radius_bounds, amplitude_bounds) = (optional("radius_bounds")?, optional("amplitude_bounds")?);
        let inputs = SpotInputs { amplitudes: amplitudes.as_ref(), radius: radius.as_ref(), center_lower: center_lower.as_ref(), center_upper: center_upper.as_ref(),
                                  radius_bounds: radius_bounds.as_ref(), amplitude_bounds: amplitude_bounds.as_ref() };
        return Ok(spots_answer(&read("images")?, origin.as_ref(), &centers, inputs, cancelled)?.to_json());
    }
    let answer = if params["images"].is_null() {
        let (x, y) = (read("x")?, read("y")?);
        let (sigma, sigma_dof, trials, warm) = (optional("sigma")?, optional("sigma_dof")?, optional("trials")?, optional("warm")?);
        let inputs = FitInputs { sigma: sigma.as_ref(), sigma_dof: sigma_dof.as_ref(), trials: trials.as_ref(), warm: warm.as_ref() };
        fit_answer(&ENGINE, model, &x, &y, inputs, cancelled)?
    } else {
        let (origin, warm) = (optional("origin")?, optional("warm")?);
        image_answer(&ENGINE, model, &read("images")?, origin.as_ref(), warm.as_ref(), cancelled)?
    };
    Ok(answer.to_json())
}

/// One `run.fit` request of a run; a run that stops ends its batch.
pub fn answer(params: &Value, lent: &Lent, stop: &AtomicBool) -> Result<Value, CallError> {
    let cancelled = || stop.load(Ordering::Relaxed);
    match respond(params, &|value| lent.array(value), Some(&cancelled)) {
        Ok(answer) => Ok(answer),
        Err(FitError::Cancelled) => Err(CallError::new(ErrorKind::Cancelled, "the run was stopped")),
        Err(error) => Err(CallError::new(ErrorKind::Refused, error.failure_text())),
    }
}

/// The same request from the offline helper (`--plugin-services`, operation `run.fit`), for
/// work of no run: its arrays inline, nothing to stop it.
pub fn offline_answer(params: &Value) -> Result<Value, String> {
    respond(params, &zlc_archive::array_wire::decode, None).map_err(|error| error.failure_text())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use zlc_core::{AnyBuffer, OwnedBuffer};

    fn array(values: Vec<f64>, shape: &[usize]) -> Array { Array { values: AnyBuffer::from(OwnedBuffer::from_vec(values)), shape: shape.to_vec() } }

    /// `[amplitude, offset, frequency, decay_time, phase]`, read from x = 0.
    fn damped(x: f64, truth: &[f64; 5]) -> f64 {
        truth[0] * (std::f64::consts::TAU * truth[2] * x + truth[4]).sin() * (-x / truth[3]).exp() + truth[1]
    }

    /// Deterministic noise, about N(0, 1): a sum of twelve uniforms from a small generator.
    fn noise(state: &mut u64) -> f64 {
        (0..12).map(|_| {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*state >> 40) as f64 / (1u64 << 24) as f64
        }).sum::<f64>() - 6.0
    }

    fn truths(cells: usize) -> Vec<[f64; 5]> {
        (0..cells).map(|cell| { let k = cell as f64 / cells.max(1) as f64; [1.0 + k, 0.5 - k, 0.4 + 0.2 * k, 8.0 + 8.0 * k, 0.3 + k] }).collect()
    }

    fn batch(truths: &[[f64; 5]], points: usize, spread: f64) -> (Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..points).map(|index| index as f64 * 0.25).collect();
        let mut state = 7;
        let y = truths.iter().flat_map(|truth| x.iter().map(|&x| damped(x, truth)).collect::<Vec<_>>()).map(|value| value + spread * noise(&mut state)).collect();
        (x, y)
    }

    #[test]
    fn a_batch_recovers_its_parameters_and_a_bad_cell_is_only_that_cell() {
        let engine = FitEngine::default();
        let (cells, points, spread) = (6, 60, 0.02);
        let truth = truths(cells);
        let (x, mut y) = batch(&truth, points, spread);
        // Cell 1 all NaN, cell 3 with five finite points for five parameters, cell 4 with holes the engine drops.
        y[points..2 * points].fill(f64::NAN);
        y[3 * points + 5..4 * points].fill(f64::NAN);
        for hole in [3, 17, 40] { y[4 * points + hole] = f64::NAN; }
        let answer = fit_answer(&engine, "damped_sine", &array(x.clone(), &[points]), &array(y.clone(), &[cells, points]), FitInputs::default(), None).unwrap();
        assert_eq!(answer.parameters, ["amplitude", "offset", "baseband_frequency", "decay_time", "phase"]);
        assert_eq!(answer.success, [true, false, true, false, true, true], "{:?}", answer.messages);
        for cell in [1, 3] {
            assert!(answer.values[cell].iter().chain(&answer.errors[cell]).all(|value| value.is_nan()) && answer.reduced_chi_square[cell].is_nan());
            assert!(!answer.messages[cell].is_empty());
        }
        for cell in [0, 2, 4, 5] {
            for (index, name) in answer.parameters.iter().enumerate() {
                let (value, error) = (answer.values[cell][index], answer.errors[cell][index]);
                assert!(error.is_finite() && error > 0.0, "cell {cell} {name}: error {error}");
                assert!((value - truth[cell][index]).abs() < 6.0 * error, "cell {cell} {name}: {value} ± {error}, truth {}", truth[cell][index]);
            }
        }

        // The answer is the engine's own, cell for cell.
        let shared: Arc<[f64]> = x.clone().into();
        let direct: Vec<FitCell> = y.chunks(points).map(|row| FitCell { data: CellData::Points { coordinates: vec![shared.clone()], observations: Some(row.to_vec().into()) },
            sigma: None, sigma_dof: None, trials: None, selected_indices: None, data_revision: 0, warm_start: None }).collect();
        let model = engine.registry.get("damped_sine").unwrap();
        let outcomes = engine.fit_batch(&model, &direct, &FitRequest::default()).unwrap();
        for (cell, outcome) in outcomes.iter().enumerate() {
            match outcome {
                Ok(result) => {
                    assert_eq!(answer.values[cell], result.parameter_values);
                    assert_eq!(answer.errors[cell], result.standard_errors);
                    assert_eq!(answer.reduced_chi_square[cell], result.reduced_chi_square);
                    assert_eq!(answer.success[cell], result.success);
                }
                Err(message) => assert_eq!((&answer.messages[cell], answer.success[cell]), (message, false)),
            }
        }

        let reply = answer.to_json();
        assert_eq!(reply["values"][1][0], Value::Null);
        assert_eq!(reply["success"][0], true);
    }

    #[test]
    fn sigma_and_warm_reach_their_cells_and_a_wrong_shape_is_refused() {
        let engine = FitEngine::default();
        let (cells, points, spread) = (3, 60, 0.02);
        let truth = truths(cells);
        let (x, y) = batch(&truth, points, spread);
        let (x, y) = (array(x, &[points]), array(y, &[cells, points]));
        let sigma = array(vec![spread; cells * points], &[cells, points]);
        // A row with a NaN (a segment before any good one) is no warm start, not a failure.
        let mut starts: Vec<f64> = truth.iter().flatten().copied().collect();
        starts[5] = f64::NAN;
        let warm = array(starts, &[cells, 5]);
        let answer = fit_answer(&engine, "damped_sine", &x, &y, FitInputs { sigma: Some(&sigma), warm: Some(&warm), ..FitInputs::default() }, None).unwrap();
        assert_eq!(answer.success, [true, true, true], "{:?}", answer.messages);
        // With the noise's own sigma the reduced chi-square is near one.
        assert!(answer.reduced_chi_square.iter().all(|chi| (0.4..1.8).contains(chi)), "{:?}", answer.reduced_chi_square);

        let short = array(vec![0.0; 3], &[3]);
        let none = FitInputs::default();
        for result in [fit_answer(&engine, "damped_sine", &short, &y, none, None), fit_answer(&engine, "damped_sine", &x, &y, FitInputs { sigma: Some(&short), ..none }, None),
                       fit_answer(&engine, "damped_sine", &x, &y, FitInputs { warm: Some(&sigma), ..none }, None), fit_answer(&engine, "no_such_model", &x, &y, none, None)] {
            assert!(result.is_err());
        }
        let empty = fit_answer(&engine, "damped_sine", &x, &array(Vec::new(), &[0, points]), none, None).unwrap();
        assert!(empty.values.is_empty() && empty.parameters.len() == 5);
    }

    #[test]
    fn trials_reach_their_cells_as_proportions() {
        // Two survival decays of 8 points, 20 trials each.
        let engine = FitEngine::default();
        let x = [0.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0];
        let k = [18.0, 13.0, 11.0, 8.0, 4.0, 4.0, 2.0, 0.0];
        let y: Vec<f64> = k.iter().chain(&[19.0, 15.0, 12.0, 9.0, 7.0, 3.0, 1.0, 1.0]).map(|k| k / 20.0).collect();
        let (x, y, trials) = (array(x.to_vec(), &[8]), array(y, &[2, 8]), array(vec![20.0; 16], &[2, 8]));
        let answer = fit_answer(&engine, "exponential_decay", &x, &y, FitInputs { trials: Some(&trials), ..FitInputs::default() }, None).unwrap();
        assert_eq!(answer.success, [true, true], "{:?}", answer.messages);
        // Each row is the engine's binomial fit of that row.
        let model = engine.registry.get("exponential_decay").unwrap();
        for cell in 0..2 {
            let mut direct = FitCell::points(vec![real_values(&x.values).unwrap()], real_values(&y.values).unwrap()[cell * 8..(cell + 1) * 8].to_vec());
            direct.trials = Some(vec![20.0; 8].into());
            let result = engine.fit(&model, &direct, &FitRequest::default()).unwrap();
            assert_eq!(result.error_basis, zlc_plot::fit::ErrorBasis::Likelihood(zlc_plot::fit::Likelihood::Binomial));
            assert_eq!((&answer.values[cell], &answer.errors[cell]), (&result.parameter_values, &result.standard_errors));
        }
        // Trials beside a sigma, or of the wrong shape, are refused (the shape by the call,
        // the sigma by each cell).
        let short = array(vec![20.0; 8], &[8]);
        assert!(fit_answer(&engine, "exponential_decay", &x, &y, FitInputs { trials: Some(&short), ..FitInputs::default() }, None).is_err());
        let sigma = array(vec![0.1; 16], &[2, 8]);
        let both = fit_answer(&engine, "exponential_decay", &x, &y, FitInputs { trials: Some(&trials), sigma: Some(&sigma), ..FitInputs::default() }, None).unwrap();
        assert!(both.success.iter().all(|s| !s) && both.messages.iter().all(|m| m.contains("an external sigma has no meaning there")), "{:?}", both.messages);
    }

    #[test]
    fn a_stopped_run_ends_its_batch() {
        let engine = FitEngine::default();
        let (x, y) = batch(&truths(2), 60, 0.02);
        let stopped = || true;
        let result = fit_answer(&engine, "damped_sine", &array(x, &[60]), &array(y, &[2, 60]), FitInputs::default(), Some(&stopped));
        assert!(matches!(result, Err(FitError::Cancelled)));

        // A Stop that comes once the batch's one bucket is solving: its cells not begun never start.
        let (cells, points) = (256, 60);
        let (x, y) = batch(&truths(cells), points, 0.02);
        let asked = std::sync::atomic::AtomicUsize::new(0);
        let begun = || asked.fetch_add(1, Ordering::Relaxed) > cells + cells / 2;
        let result = fit_answer(&engine, "damped_sine", &array(x, &[points]), &array(y, &[cells, points]), FitInputs::default(), Some(&begun));
        assert!(matches!(result, Err(FitError::Cancelled)));
        assert!(asked.load(Ordering::Relaxed) < 2 * cells, "{asked:?}");
    }

    /// `exp(-((t - centre) / radius)^2)` averaged over the unit pixel round `at` (a fine midpoint sum).
    fn averaged(at: f64, centre: f64, radius: f64) -> f64 {
        let fine = 256;
        (0..fine).map(|s| at + (s as f64 + 0.5) / fine as f64 - 0.5).map(|t| (-((t - centre) / radius).powi(2)).exp()).sum::<f64>() / fine as f64
    }

    /// Spots `[amplitude, offset, radius_x, radius_y, center_x, center_y]` (the offset of the
    /// first) on a `size`-square patch whose first pixel is at `origin`, each pixel their average
    /// over it; pixels with `column >= cut` are not the patch's (NaN).
    fn spots_patch(truths: &[[f64; 6]], size: usize, origin: [f64; 2], cut: usize, state: &mut u64) -> Vec<f64> {
        (0..size).flat_map(|row| (0..size).map(move |column| (row, column))).map(|(row, column)| {
            let (x, y) = (origin[0] + column as f64, origin[1] + row as f64);
            let value = truths.iter().map(|truth| truth[0] * averaged(x, truth[4], truth[2]) * averaged(y, truth[5], truth[3])).sum::<f64>() + truths[0][1];
            if column >= cut { f64::NAN } else { value + 0.01 * noise(state) }
        }).collect()
    }

    fn spot_patch(truth: &[f64; 6], origin: [f64; 2], cut: usize, state: &mut u64) -> Vec<f64> { spots_patch(&[*truth], 9, origin, cut, state) }

    #[test]
    fn image_patches_answer_in_the_frames_coordinates() {
        let engine = FitEngine::default();
        let truths = [[5.0, 1.0, 1.3, 1.6, 104.3, 57.8], [3.0, 0.5, 1.1, 1.1, 12.6, 200.4], [4.0, 0.0, 1.5, 1.2, 33.2, 41.1], [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]];
        let origins = [[100.0, 54.0], [9.0, 196.0], [30.0, 37.0], [0.0, 0.0]];
        // Patch 2 is cut at a frame's edge after six columns; patch 3 has no pixel at all.
        let cuts = [9, 9, 6, 0];
        let mut state = 11;
        let pixels: Vec<f64> = (0..4).flat_map(|cell| spot_patch(&truths[cell], origins[cell], cuts[cell], &mut state)).collect();
        let images = array(pixels.clone(), &[4, 9, 9]);
        let origin = array(origins.iter().flatten().copied().collect(), &[4, 2]);
        let answer = image_answer(&engine, "anisotropic_gaussian_center", &images, Some(&origin), None, None).unwrap();
        assert_eq!(answer.parameters, ["amplitude", "offset", "radius_x", "radius_y", "center_x", "center_y"]);
        assert_eq!(answer.success, [true, true, true, false], "{:?}", answer.messages);
        for cell in 0..3 {
            for (index, name) in answer.parameters.iter().enumerate() {
                let (value, error) = (answer.values[cell][index], answer.errors[cell][index]);
                assert!((value - truths[cell][index]).abs() < 6.0 * error + 1e-9, "cell {cell} {name}: {value} ± {error}, truth {}", truths[cell][index]);
            }
        }
        // The answer is the engine's own fit of the patch at its place in the frame.
        let model = engine.registry.get("anisotropic_gaussian_center").unwrap();
        let placed = RegularImageFitInput::new((0..9).map(|column| origins[0][0] + column as f64).collect(), (0..9).map(|row| origins[0][1] + row as f64).collect(),
                                               pixels[..81].to_vec(), None, None).unwrap();
        let direct = engine.fit(&model, &FitCell::image(placed), &FitRequest::default()).unwrap();
        for (index, (value, expected)) in answer.values[0].iter().zip(&direct.parameter_values).enumerate() {
            assert!((value - expected).abs() <= 1e-6 * expected.abs().max(1.0), "parameter {index}: {value} vs {expected}");
        }
        // A warm start is read in the frame's coordinates; a row with a NaN is none.
        let mut starts: Vec<f64> = truths.iter().flatten().copied().collect();
        starts[6] = f64::NAN;
        let warmed = image_answer(&engine, "anisotropic_gaussian_center", &images, Some(&origin), Some(&array(starts, &[4, 6])), None).unwrap();
        assert_eq!(warmed.success, [true, true, true, false], "{:?}", warmed.messages);
        assert!((warmed.values[0][4] - answer.values[0][4]).abs() < 1e-6, "{} vs {}", warmed.values[0][4], answer.values[0][4]);
        // A series model, a wrong shape and a non-finite origin are refused; a Stop ends the batch.
        assert!(image_answer(&engine, "damped_sine", &images, None, None, None).is_err());
        assert!(image_answer(&engine, "anisotropic_gaussian_center", &array(pixels.clone(), &[4, 81]), None, None, None).is_err());
        assert!(image_answer(&engine, "anisotropic_gaussian_center", &images, Some(&array(vec![f64::NAN; 8], &[4, 2])), None, None).is_err());
        let stopped = || true;
        assert!(matches!(image_answer(&engine, "anisotropic_gaussian_center", &images, None, None, Some(&stopped)), Err(FitError::Cancelled)));
    }

    /// Groups of overlapping spots: each cell's spots fitted together with shared widths, centres
    /// in the frame's coordinates within the caller's bounds, padding rows NaN, a cell of another
    /// count in its own batch, and a width held at its bound flagged.
    #[test]
    fn spot_groups_answer_each_spot_in_the_frames_coordinates() {
        let size = 13;
        let groups: [&[[f64; 6]]; 3] = [
            &[[300.0, 20.0, 1.6, 1.4, 104.3, 57.8], [150.0, 20.0, 1.6, 1.4, 107.2, 58.9]],
            &[[200.0, 5.0, 2.0, 1.8, 15.6, 30.1], [120.0, 5.0, 2.0, 1.8, 13.1, 33.4]],
            &[[250.0, 8.0, 1.2, 1.2, 46.4, 70.2]],
        ];
        let origins = [[99.0, 52.0], [9.0, 26.0], [40.0, 64.0]];
        let mut state = 5;
        let pixels: Vec<f64> = (0..3).flat_map(|cell| spots_patch(groups[cell], size, origins[cell], size, &mut state)).collect();
        let images = array(pixels.clone(), &[3, size, size]);
        let origin = array(origins.iter().flatten().copied().collect(), &[3, 2]);
        // Starts on whole pixels; the third cell has one spot and a padding row.
        let mut centres = Vec::new();
        for group in &groups {
            for k in 0..2 {
                match group.get(k) { Some(truth) => centres.extend([truth[4].round(), truth[5].round()]), None => centres.extend([f64::NAN, f64::NAN]) }
            }
        }
        let lower: Vec<f64> = centres.iter().map(|c| c - 1.0).collect();
        let upper: Vec<f64> = centres.iter().map(|c| c + 1.0).collect();
        let (centers, center_lower, center_upper) = (array(centres.clone(), &[3, 2, 2]), array(lower, &[3, 2, 2]), array(upper, &[3, 2, 2]));
        let positive = array(vec![0.0, f64::INFINITY], &[2]);
        let inputs = SpotInputs { center_lower: Some(&center_lower), center_upper: Some(&center_upper), amplitude_bounds: Some(&positive), ..SpotInputs::default() };
        let answer = spots_answer(&images, Some(&origin), &centers, inputs, None).unwrap();
        assert_eq!(answer.success, [true, true, true], "{:?}", answer.messages);
        for (cell, group) in groups.iter().enumerate() {
            let (shared, errors) = (answer.shared[cell], answer.shared_errors[cell]);
            for (index, want) in [(0, group[0][1]), (1, group[0][2]), (2, group[0][3])] {
                assert!((shared[index] - want).abs() < 6.0 * errors[index] + 1e-9, "cell {cell} shared {index}: {} ± {} vs {want}", shared[index], errors[index]);
            }
            for (k, truth) in group.iter().enumerate() {
                let (spot, errors) = (answer.spots[cell][k], answer.spot_errors[cell][k]);
                for (index, want) in [(0, truth[0]), (1, truth[4]), (2, truth[5])] {
                    assert!((spot[index] - want).abs() < 6.0 * errors[index] + 1e-9, "cell {cell} spot {k} {index}: {} ± {} vs {want}", spot[index], errors[index]);
                }
            }
            assert!(!answer.shared_at_bound[cell].iter().chain(answer.spot_at_bound[cell].iter().flatten()).any(|&b| b), "{:?}", answer.spot_at_bound[cell]);
        }
        assert!(answer.spots[2][1].iter().all(|v| v.is_nan()));
        // A width held below its truth ends on its bound, and says so.
        let held = array(vec![0.5, 1.0, 0.5, 4.0], &[2, 2]);
        let inputs = SpotInputs { radius_bounds: Some(&held), ..inputs };
        let answer = spots_answer(&images, Some(&origin), &centers, inputs, None).unwrap();
        assert!((0..3).all(|cell| answer.shared_at_bound[cell] == [false, true, false] && (answer.shared[cell][1] - 1.0).abs() < 1e-6), "{:?} {:?}", answer.shared_at_bound, answer.shared);
        // A centre with one coordinate is refused; a Stop ends the batch.
        let half = array(vec![1.0, f64::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0], &[3, 2, 2]);
        assert!(spots_answer(&images, Some(&origin), &half, SpotInputs::default(), None).is_err());
        let stopped = || true;
        assert!(matches!(spots_answer(&images, Some(&origin), &centers, SpotInputs::default(), Some(&stopped)), Err(FitError::Cancelled)));
        // The request reaches it by its `centers`.
        let reply = respond(&json!({"images": "images", "origin": "origin", "centers": "centers"}), &|value| Ok(match value.as_str() {
            Some("images") => array(pixels.clone(), &[3, size, size]), Some("origin") => array(origins.iter().flatten().copied().collect(), &[3, 2]),
            _ => array(centres.clone(), &[3, 2, 2]) }), None).unwrap();
        assert_eq!(reply["success"], json!([true, true, true]));
        assert_eq!(reply["values"]["center_x"][2][1], Value::Null);
    }

    #[test]
    fn the_catalogue_is_the_series_models() {
        let catalogue = fit_models();
        let models = catalogue["models"].as_array().unwrap();
        let damped = models.iter().find(|row| row["id"] == "damped_sine").unwrap();
        assert_eq!(damped["label"], "Damped sine");
        assert_eq!(damped["parameters"][2], json!({"name": "baseband_frequency", "unit_relation": "inverse_axis_0"}));
        for model in builtin_fit_models() {
            let listed = models.iter().find(|row| row["id"] == model.model_id.as_str());
            assert_eq!(listed.is_some(), fits_a_series(&model), "{}", model.model_id);
            if let Some(row) = listed { assert_eq!(row["parameters"].as_array().unwrap().len(), model.parameters.len()); }
        }
    }

    /// `cargo test ... a_thousand_cells_take -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing, read by hand"]
    fn a_thousand_cells_take() {
        let engine = FitEngine::default();
        let (cells, points) = (1000, 60);
        let (x, y) = batch(&truths(cells), points, 0.02);
        let (x, y) = (array(x, &[points]), array(y, &[cells, points]));
        for round in 0..3 {
            let started = Instant::now();
            let answer = fit_answer(&engine, "damped_sine", &x, &y, FitInputs::default(), None).unwrap();
            let good = answer.success.iter().filter(|success| **success).count();
            println!("round {round}: {cells} cells of {points} points, damped_sine: {:.1} ms, {good} succeeded", started.elapsed().as_secs_f64() * 1e3);
        }
    }
}
