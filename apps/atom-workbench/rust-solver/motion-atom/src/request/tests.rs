use super::*;
use crate::testing::scene;
use serde_json::json;

/// The sample request: the tweezer and one travelling beam (`testing`).
fn sample() -> Request {
    scene("travelling")
}

/// The native line of a request, as the app writes it (contract §1.1): the options of a trajectory alone, the model
/// with the fields motion does not read, and the motion block.
fn native(r: &Request) -> Value {
    let operator = |m: &Mat| json!({"real": m.data.iter().map(|z| z.re).collect::<Vec<_>>(), "imag": m.data.iter().map(|z| z.im).collect::<Vec<_>>()});
    let beams: Vec<Value> = r
        .beams
        .iter()
        .map(|b| {
            json!({"id": b.id, "name": b.name, "direction": b.direction, "waveNumberPerUm": b.wave_number, "waistUm": b.waist,
                "intensityMWcm2": 1.0, "frequencyIndex": b.frequency_index, "coupling": operator(&b.coupling),
                "counterCoupling": operator(&b.counter_coupling), "outsideShift": operator(&Mat::zeros(STATES, STATES)),
                "electricField": b.field.iter().map(|z| json!({"re": z.re, "im": z.im})).collect::<Vec<_>>()})
        })
        .collect();
    let forms: Vec<Value> = r
        .outside_forms
        .iter()
        .map(|f| {
            json!({"frequencyIndex": f.frequency_index, "matrices": f.matrices.iter().map(operator).collect::<Vec<_>>(),
            "transitions": f.transitions.iter().map(|t| json!({"name": t.name, "mixing": t.mixing, "shift": t.shift})).collect::<Vec<_>>()})
        })
        .collect();
    let samples = r.times_us.len();
    json!({"id": 7, "modelSchema": "rb87-full/2", "progress": true,
        "options": {"durationUs": r.times_us[samples - 1], "samples": samples, "includeMean": false,
            "meanOnly": false, "meanHorizonUs": 1e6, "device": "gpu"},
        "model": {"dimension": STATES, "states": r.states, "initialReal": r.initial_density.data.iter().map(|z| z.re).collect::<Vec<_>>(),
            "initialImag": r.initial_density.data.iter().map(|z| z.im).collect::<Vec<_>>(),
            "frequencyCoordinates": {"frequenciesMHz": r.frequencies_mhz},
            "motion": {"axis": "3d", "trapBeamId": r.beams[r.trap_beam].id, "temperatureUK": r.temperature_uk, "massKg": r.mass_kg,
                "fieldVectorG": [0.0, 0.0, 1.5], "hamiltonian": operator(&r.hamiltonian), "frameFrequenciesMHz": r.frame_frequencies_mhz,
                "beams": beams, "outsideForms": forms, "emission": r.emission.iter().map(operator).collect::<Vec<_>>()}}})
}

/// A label reads as its level; a label of no manifold, F or m is refused; `levels` reads all 32 in order.
#[test]
fn a_label_is_its_level() {
    assert_eq!(Level::parse("D2-3--2"), Ok(Level { manifold: Manifold::D2, f: 3, m: -2 }));
    assert!(Level::parse("ground-2-1").unwrap().is_ground());
    assert!(!Level::parse("D1-1-0").unwrap().is_ground());
    for bad in ["D3-1-0", "ground-x-0", "ground-1", "ground"] {
        assert!(Level::parse(bad).unwrap_err().contains("not manifold-F-m"), "{bad}");
    }
    let levels = sample().levels().unwrap();
    assert_eq!(levels.len(), STATES);
    assert_eq!(levels[3], Level { manifold: Manifold::Ground, f: 2, m: -2 });
}

/// Every named scene passes the request's checks, and each structural fault of contract §2.4 is refused with its
/// message.
#[test]
fn a_request_is_refused_for_each_fault_of_its_own() {
    for name in ["tweezer", "two-level-rest", "travelling", "standing-1d", "tweezer-beam", "six-beam-3d", "six-beam-3d~tilt20~ellip10"] {
        assert_eq!(scene(name).validate(), Ok(()), "{name}");
    }
    let refused = |change: &dyn Fn(&mut Request), says: &str| {
        let mut r = sample();
        change(&mut r);
        let e = r.validate().expect_err(says);
        assert!(e.contains(says), "{says}: {e}");
    };
    refused(&|r| r.beams[0].waist = None, NO_WAIST);
    refused(&|r| r.beams[1].coupling[(0, 1)] = C64::real(1.0), "excited ← ground");
    refused(&|r| drop(r.outside_forms.pop()), "outside forms, not one");
    refused(&|r| r.outside_forms.push(r.outside_forms[0].clone()), "outside forms, not one");
    refused(&|r| r.hamiltonian[(0, 1)] = C64::real(1e-30), "H0 must be diagonal");
    refused(&|r| r.frame_frequencies_mhz[20] += 1.0, "The frames are 0 for the ground states");
    refused(&|r| r.initial_density[(4, 5)] = C64::real(0.1), "trace/Hermitian");
    refused(
        &|r| {
            r.initial_density[(4, 5)] = C64::real(1e-30);
            r.initial_density[(5, 4)] = C64::real(1e-30);
        },
        "diagonal in the model basis",
    );
    refused(
        &|r| {
            r.initial_density = Mat::zeros(STATES, STATES);
            r.initial_density[(20, 20)] = C64::ONE;
        },
        ON_GROUND,
    );
    let mut rounded = sample();
    rounded.initial_density[(20, 20)] = C64::real(motion_core::units::UNIT_ROUNDOFF);
    assert_eq!(rounded.validate(), Ok(()));
    refused(
        &|r| {
            r.initial_density[(0, 0)] = C64::real(-0.25);
            r.initial_density[(1, 1)] = C64::real(0.25);
        },
        "not positive semidefinite",
    );
    refused(&|r| r.times_us[5] += 1e-6, "evenly spaced");
    refused(&|r| r.times_us[0] = 1e-3, "the first at 0");
    refused(&|r| r.times_us = (0..=MOST_SAMPLES).map(|i| i as f64).collect(), "2 to 2000 samples");
    refused(&|r| r.times_us = (0..11).map(|i| 2e6 * i as f64).collect(), "limited to 10 s");
    refused(&|r| r.states[0] = "ground-x-0".into(), "not manifold-F-m");
    refused(&|r| r.states.swap(7, 8), "ground states first and no other");
    refused(&|r| drop(r.states.pop()), FULL_MODEL);
    refused(&|r| r.initial_density[(3, 3)] = C64::new(f64::NAN, 0.0), "The initial density has a nonfinite entry");
    refused(&|r| r.beams[1].field[2] = C64::new(f64::NAN, 0.0), "electric field");
    refused(&|r| r.beams[1].field = [C64::ZERO; 3], "electric field is zero");
    refused(&|r| r.emission[1][(20, 0)] = C64::real(1.0), "ground ← excited");
    refused(&|r| r.mass_kg = 0.0, ATOM);
    refused(&|r| r.beams[1].wave_number = -1.0, "Beam probe needs a finite direction");
    refused(&|r| r.beams[1].wave_number = std::f64::consts::TAU / 0.852, "不在 D1/D2");
}

/// The tweezer's light is the one beam named (the user's rule, 2026-11-20): its reflection -- a beam of its frequency
/// beside it -- is refused with both beams named; a reflection of other light is taken.
#[test]
fn a_reflection_of_the_tweezer_is_refused_and_one_of_other_light_is_taken() {
    let r = sample();
    let reflection = |b: &Beam, id: &str| Beam { id: id.into(), name: id.into(), direction: b.direction.map(|x| -x), ..b.clone() };
    let mut tweezer = r.clone();
    tweezer.beams.push(reflection(&r.beams[0], "tweezer-reflection"));
    let e = tweezer.validate().expect_err("the tweezer's reflection");
    assert!(e.contains("光束 tweezer-reflection（tweezer-reflection）与光镊 tweezer（tweezer）同频") && e.contains("光镊不能有反射光"), "{e}");
    let mut probe = r.clone();
    probe.beams.push(reflection(&r.beams[1], "probe-reflection"));
    assert_eq!(probe.validate(), Ok(()));
}

/// The native line maps onto the request it was written from, every field (the times linspace(0, durationUs, samples)
/// to the last bit), whatever the fields hold that the solver does not read; and each check of the JSON layer refuses
/// its fault with its message.
#[test]
fn a_native_line_maps_onto_its_request_and_its_faults_are_refused() {
    let r = sample();
    assert_eq!(Request::from_native(&native(&r)), Ok(r.clone()));
    let mut unread = native(&r);
    unread["model"]["initialIndex"] = json!("none");
    unread["model"]["motion"]["fieldVectorG"] = json!("in H0");
    unread["model"]["motion"]["beams"][1]["intensityMWcm2"] = json!(-1);
    unread["model"]["motion"]["beams"][1]["outsideShift"] = json!({"real": [], "imag": []});
    assert_eq!(Request::from_native(&unread), Ok(r.clone()));
    // The quantities the solver controls: every one where none is named; else those named, each once.
    let controls = |names: Value| {
        let mut line = native(&r);
        line["options"]["control"] = names;
        Request::from_native(&line)
    };
    assert_eq!(r.control, crate::Control::ALL);
    assert_eq!(controls(json!(["populations", "temperature", "loss"])), Ok(r.clone()));
    assert_eq!(controls(json!(["temperature"])).unwrap().control, crate::Control { temperature: true, loss: false, populations: false });
    assert_eq!(controls(json!([])).unwrap().control, crate::Control { temperature: false, loss: false, populations: false });
    for names in [json!(["temperature", "temperature"]), json!(["photons"]), json!("temperature"), json!([1])] {
        let e = controls(names).expect_err("not a list of the names");
        assert!(e.contains("options.control"), "{e}");
    }
    let refused = |change: &dyn Fn(&mut Value), says: &str| {
        let mut line = native(&sample());
        change(&mut line);
        let e = Request::from_native(&line).expect_err(says);
        assert!(e.contains(says), "{says}: {e}");
    };
    refused(&|l| l["options"]["includeMean"] = json!(true), TRAJECTORY_ALONE);
    refused(&|l| drop(l["options"].as_object_mut().unwrap().remove("includeMean")), TRAJECTORY_ALONE);
    refused(&|l| l["options"]["meanOnly"] = json!(true), TRAJECTORY_ALONE);
    refused(&|l| l["model"]["motion"]["axis"] = json!("1d"), ONLY_3D);
    refused(&|l| l["model"]["motion"]["spin"] = json!(1), "unknown field `spin` in the motion block");
    refused(&|l| l["model"]["motion"]["beams"][0]["polarization"] = json!(1), "unknown field `polarization` in a beam");
    refused(&|l| l["model"]["motion"]["beams"][1]["electricField"][0]["phase"] = json!(0), "unknown field `phase`");
    refused(&|l| l["model"]["motion"]["outsideForms"][0]["scale"] = json!(1), "unknown field `scale` in an outside form");
    refused(&|l| drop(l["model"]["motion"]["beams"][1].as_object_mut().unwrap().remove("electricField")), "missing field `electricField` in beam probe");
    refused(&|l| drop(l["model"]["motion"].as_object_mut().unwrap().remove("outsideForms")), "missing field `outsideForms`");
    refused(&|l| drop(l["model"]["motion"].as_object_mut().unwrap().remove("fieldVectorG")), "missing field `fieldVectorG` in the motion block");
    refused(&|l| drop(l["model"]["motion"]["beams"][1].as_object_mut().unwrap().remove("intensityMWcm2")), "missing field `intensityMWcm2` in beam probe");
    refused(&|l| l["model"]["motion"]["trapBeamId"] = json!("lattice"), "trapBeamId lattice names none of its beams");
    refused(&|l| drop(l["model"]["motion"]["emission"].as_array_mut().unwrap().pop()), "three emission operators");
    refused(&|l| l["model"]["dimension"] = json!(31), FULL_MODEL);
    refused(&|l| l["options"]["durationUs"] = json!(0), "The trajectory duration must be a positive finite time");
    refused(&|l| l["options"]["durationUs"] = json!(1.5e7), "The trajectory duration is limited to 10 s (requested 15 s)");
    refused(&|l| l["options"]["samples"] = json!(1), "A trajectory has 2 to 2000 samples (requested 1)");
    refused(&|l| l["options"]["device"] = json!("tpu"), "options.device");
    refused(&|l| drop(l["model"]["motion"]["outsideForms"][0]["matrices"].as_array_mut().unwrap().pop()), "An outside form has nine matrices");
    refused(&|l| drop(l["model"]["motion"]["hamiltonian"]["real"].as_array_mut().unwrap().pop()), "The motion block's H0 must be a 32 x 32 row-major matrix");
    refused(&|l| drop(l["model"].as_object_mut().unwrap().remove("initialImag")), "missing field `initialImag` in the model");
    refused(&|l| l["model"]["initialReal"][0] = json!(0.5), "trace/Hermitian");
    refused(&|l| l["model"]["motion"]["temperatureUK"] = json!(-30), ATOM);
    // The atom held at the focus: neither the axis nor the temperature; its long-time means may be asked, with the
    // trajectory or alone; one of the two without the other is neither kind.
    let held = |options: &dyn Fn(&mut Value)| {
        let mut line = native(&sample());
        let motion = line["model"]["motion"].as_object_mut().unwrap();
        motion.remove("axis");
        motion.remove("temperatureUK");
        options(&mut line);
        Request::from_native(&line).unwrap()
    };
    assert_eq!(held(&|_| {}), Request { temperature_uk: None, ..r.clone() });
    assert_eq!(held(&|l| l["options"]["includeMean"] = json!(true)), Request { temperature_uk: None, mean_horizons_us: MEAN_HORIZONS_US.to_vec(), ..r.clone() });
    assert_eq!(held(&|l| l["options"]["meanOnly"] = json!(true)), Request { temperature_uk: None, mean_horizons_us: MEAN_HORIZONS_US.to_vec(), times_us: vec![], ..r.clone() });
    refused(&|l| drop(l["model"]["motion"].as_object_mut().unwrap().remove("temperatureUK")), MOVING_OR_HELD);
    refused(&|l| drop(l["model"]["motion"].as_object_mut().unwrap().remove("axis")), MOVING_OR_HELD);
    // A scene without a tweezer is refused, moving or held, with the one reason.
    refused(&|l| drop(l["model"]["motion"].as_object_mut().unwrap().remove("trapBeamId")), NEEDS_TRAP);
    refused(
        &|l| {
            let motion = l["model"]["motion"].as_object_mut().unwrap();
            motion.remove("trapBeamId");
            motion.remove("axis");
            motion.remove("temperatureUK");
        },
        NEEDS_TRAP,
    );
}
