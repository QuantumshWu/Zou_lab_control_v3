//! Runtime test data of the same-shot group -- a camera's image and the Occupancy that judges
//! it -- for the tests here and a host's own.
use std::sync::Arc;

use serde_json::{json, Value};
use zlc_core::dataset::{DataBlock, Validity};
use zlc_core::runtime::{Bundle, Declaration, Input, Publication, Storage};
use zlc_core::schema::{Axis, Coordinates, DatasetSchema, Domain, DomainRole, ValidityContract, ValueSchema};
use zlc_core::{DType, OwnedBuffer};

const SITES: usize = 2;
fn axis(id: &str, role: &str, len: usize, frame: Option<&str>) -> Arc<Axis> {
    Axis::new(id.into(), id.into(), role.into(), Coordinates::Index { origin: 0, len }, None, frame.map(Into::into), None, None).unwrap()
}
pub fn image_schema() -> Arc<DatasetSchema> {
    DatasetSchema::new(Domain::dense(vec![1], vec![axis("repeat", "repeat", 1, None)]).unwrap(),
        Domain::dense(vec![3], vec![axis("frame", "readout-event", 3, None)]).unwrap(),
        Domain::dense(vec![2, 3], vec![axis("y", "spatial-y", 2, Some("camera")), axis("x", "spatial-x", 3, Some("camera"))]).unwrap(),
        ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap()
}
pub fn status_schema() -> Arc<DatasetSchema> {
    let image = image_schema();
    DatasetSchema::new(image.domain(DomainRole::Repeat).clone(), image.domain(DomainRole::Point).clone(),
        Domain::dense(vec![SITES], vec![axis("site", "site", SITES, None)]).unwrap(),
        ValueSchema::new(DType::Bool, None, None, ValidityContract::Value).unwrap()).unwrap()
}
/// The run record of an Occupancy run: where its sites are on the camera's image.
pub fn geometry() -> Value {
    json!({"image_point_overlay_geometry": {"coordinate_frame": "camera", "x_axis_id": "x", "y_axis_id": "y", "point_ids": ["a", "b"],
        "coordinates_xy": [[0.0, 0.0], [1.0, 1.0]], "labels": ["a", "b"], "status_axis_id": "site", "status_coordinates": [0, 1]}})
}
pub fn event(schema: &Arc<DatasetSchema>, signal: &str, ordinal: u64, parents: Vec<Arc<Publication>>) -> Bundle {
    let data: zlc_core::AnyBuffer = if schema.value().dtype() == DType::Bool { OwnedBuffer::from_vec(vec![true; schema.value_len()]).into() }
        else { OwnedBuffer::from_vec(vec![ordinal as f64; schema.value_len()]).into() };
    Bundle { inputs: vec![Input::Event { signal: signal.into(), ordinal, origin: None, shot_time: None,
        data: DataBlock::new(schema.clone(), data, Validity::Uniform(true), None).unwrap() }], metadata: json!({}), parents }
}
pub fn latest(signal: &str, schema: &Arc<DatasetSchema>) -> Vec<Declaration> { vec![Declaration { signal: signal.into(), schema: schema.clone(), storage: Storage::Latest }] }
