use std::borrow::Cow;
use std::collections::BTreeMap;
use crate::AnyBuffer;
use super::{Tensor, numeric, statistics};
use super::tensor::product;

#[derive(Clone)]
pub enum Step { Mapped { axis: usize, codes: Vec<usize>, size: usize }, Dense { axes: Vec<usize>, expand: bool, shape: Vec<usize>, kept_positions: Vec<usize> } }

fn dimensions(shape: &[usize], step: &Step) -> Result<Vec<usize>, String> {
    if shape.contains(&0) { return Err("a reduction cannot have an empty dimension".into()); }
    let mut out = shape.to_vec();
    match step {
        Step::Mapped { axis, codes, size } => {
            if *axis >= shape.len() || codes.len() != shape[*axis] || *size == 0 || codes.iter().any(|n| *n >= *size) {
                return Err("mapped reduction codes must cover the selected dimension".into());
            }
            out[*axis] = *size;
        }
        Step::Dense { axes, expand, .. } => {
            let mut seen = std::collections::HashSet::new();
            if axes.iter().any(|axis| *axis >= shape.len() || !seen.insert(*axis)) { return Err("dense reduction axes must be unique valid dimensions".into()); }
            out = shape.iter().enumerate().filter_map(|(i, n)| (!axes.contains(&i)).then_some(*n)).collect();
            if *expand { out.push(1); }
        }
    }
    product(&out)?;
    Ok(out)
}

/// Where each element of an array ends up through `steps`: in the output element at the sum of one number of
/// each of its axes, so going through an array adds and never divides.
struct Slots { places: Vec<Vec<usize>>, first: usize, shape: Vec<usize> }

impl Slots {
    fn new(array: &[usize], steps: &[Step]) -> Result<Self, String> {
        let mut shape = array.to_vec();
        // Of each axis there is now: which of the array's it is (none, of one put in), and where along it that one's positions are.
        let mut axes: Vec<(Option<usize>, Vec<usize>)> = array.iter().enumerate().map(|(axis, size)| (Some(axis), (0..*size).collect())).collect();
        for step in steps {
            let next = dimensions(&shape, step)?;
            match step {
                Step::Mapped { axis, codes, .. } => for place in &mut axes[*axis].1 { *place = codes[*place]; },
                Step::Dense { axes: gone, expand, .. } => {
                    axes = axes.into_iter().enumerate().filter(|(axis, _)| !gone.contains(axis)).map(|(_, held)| held).collect();
                    if *expand { axes.push((None, vec![0])); }
                }
            }
            shape = next;
        }
        let (mut places, mut first, mut stride) = (array.iter().map(|size| vec![0; *size]).collect::<Vec<_>>(), 0, 1);
        for ((of, along), size) in axes.into_iter().zip(&shape).rev() {
            match of {
                Some(axis) => places[axis] = along.into_iter().map(|place| place * stride).collect(),
                None => first += along[0] * stride,
            }
            stride *= size;
        }
        Ok(Self { places, first, shape })
    }

    /// Every element in order: which it is, and the output element it goes to.
    fn each(&self, mut visit: impl FnMut(usize, usize)) {
        if self.places.iter().any(Vec::is_empty) { return; }
        let Some((last, outer)) = self.places.split_last() else { return visit(0, self.first) };
        let (mut at, mut element) = (vec![0; outer.len()], 0);
        loop {
            let slot = self.first + outer.iter().zip(&at).map(|(places, at)| places[*at]).sum::<usize>();
            for place in last { visit(element, slot + place); element += 1; }
            let Some(axis) = (0..outer.len()).rev().find(|axis| at[*axis] + 1 < outer[*axis].len()) else { return };
            at[axis] += 1;
            at[axis + 1..].fill(0);
        }
    }
}

fn extreme(a: f64, b: f64, min: bool) -> f64 {
    if a.is_nan() || if min { a < b } else { a > b } { a } else { b }
}
fn flag(value: bool) -> f64 { if value { 1.0 } else { 0.0 } }

fn apply(values: &[f64], shape: &[usize], steps: &[Step], operation: &str) -> Result<Vec<f64>, String> {
    let (mut values, mut shape) = (Cow::Borrowed(values), shape.to_vec());
    for step in steps {
        let next = dimensions(&shape, step)?;
        let out = match (step, operation) {
            (Step::Dense { axes, .. }, "min" | "max") => numeric::extreme_reduce(&values, &shape, axes, None, None, numeric::Extremes::of('f', 8), operation == "min"),
            (Step::Dense { axes, .. }, "sum") => numeric::add_reduce(&values, &shape, axes, None, false),
            _ => {
                let (fill, join): (f64, fn(f64, f64) -> f64) = match operation {
                    "min" => (f64::INFINITY, |a, b| extreme(a, b, true)), "max" => (f64::NEG_INFINITY, |a, b| extreme(a, b, false)),
                    "any" => (0.0, |a, b| flag(a != 0.0 || b != 0.0)), "all" => (1.0, |a, b| flag(a != 0.0 && b != 0.0)), _ => (0.0, |a, b| a + b),
                };
                let mut out = vec![fill; product(&next)?];
                Slots::new(&shape, std::slice::from_ref(step))?.each(|i, slot| out[slot] = join(out[slot], values[i]));
                out
            }
        };
        (values, shape) = (Cow::Owned(out), next);
    }
    Ok(values.into_owned())
}

pub type Planes = BTreeMap<String, Tensor>;

pub fn measure(data: &Tensor, flags: &[bool], sigma: Option<&Tensor>, steps: &[Step], operation: &str) -> Result<Planes, String> {
    let values = data.reals()?;
    if flags.len() != values.len() { return Err("validity shape differs from values".into()); }
    let flags: Vec<bool> = flags.iter().zip(&values).map(|(v,x)| *v && x.is_finite()).collect();
    if !["sum", "mean", "std", "count", "min", "max", "any", "all"].contains(&operation) { return Err("unknown statistic".into()); }
    if matches!(operation, "any" | "all") && !matches!(data.values, AnyBuffer::Bool(_)) { return Err("any/all require boolean values".into()); }
    let slots = Slots::new(&data.shape, steps)?;
    let (shape, size) = (slots.shape.clone(), product(&slots.shape)?);
    let counted = |flags: &[bool]| { let mut n = vec![0i64; size]; slots.each(|i, slot| n[slot] += i64::from(flags[i])); n };
    let n = counted(&flags);
    let taken = |fill: f64| values.iter().zip(&flags).map(|(value, valid)| if *valid { *value } else { fill }).collect::<Vec<_>>();
    let mut part = Planes::new();
    if matches!(operation, "mean" | "std") {
        let mut first = vec![None; size];
        slots.each(|i, slot| if flags[i] && first[slot].is_none() { first[slot] = Some(values[i]); });
        let anchors: Vec<f64> = first.into_iter().map(|value| value.unwrap_or(0.0)).collect();
        let mut centered = vec![0.0; values.len()];
        slots.each(|i, slot| if flags[i] { centered[i] = values[i] - anchors[slot]; });
        let sums = apply(&centered, &data.shape, steps, "sum")?;
        let local: Vec<f64> = sums.iter().zip(&n).map(|(sum,n)| if *n>0 { *sum / *n as f64 } else { 0.0 }).collect();
        slots.each(|i, slot| if flags[i] { centered[i] -= local[slot]; });
        for value in &mut centered { *value *= *value; }
        let m2 = apply(&centered, &data.shape, steps, "sum")?;
        part.insert("mean".into(), Tensor::from_reals(anchors.iter().zip(local).map(|(a,b)| *a+b).collect(), shape.clone()));
        part.insert("m2".into(), Tensor::from_reals(m2, shape.clone()));
        // A mean of booleans is a proportion: its uncertainty is that of
        // `successes` out of `n` trials, not the spread of zeros and ones.
        if operation == "mean" && matches!(data.values, AnyBuffer::Bool(_)) {
            let hits: Vec<f64> = values.iter().zip(&flags).map(|(v,ok)| if *ok && *v != 0.0 { 1.0 } else { 0.0 }).collect();
            part.insert("successes".into(), Tensor::from_reals(apply(&hits,&data.shape,steps,"sum")?,shape.clone()));
        } else if operation == "mean" { if let Some(sigma) = sigma {
            if sigma.shape != data.shape { return Err("sigma shape differs from values".into()); }
            let squares: Vec<f64> = sigma.reals()?.iter().zip(&flags).map(|(v,valid)| if *valid { v*v } else { 0.0 }).collect();
            part.insert("stated".into(), Tensor::from_reals(apply(&squares,&data.shape,steps,"sum")?,shape.clone()));
        } }
    } else if operation == "sum" {
        if matches!(data.values,AnyBuffer::Bool(_)) {
            let flags: Vec<bool> = flags.iter().zip(&values).map(|(v,x)| *v && *x!=0.0).collect();
            part.insert("total".into(), Tensor::from_counts(counted(&flags),shape.clone()));
        } else {
            part.insert("total".into(),Tensor::from_reals(apply(&taken(0.0),&data.shape,steps,"sum")?,shape.clone()));
        }
    } else if matches!(operation,"min"|"max") {
        let fill=if operation=="min"{f64::INFINITY}else{f64::NEG_INFINITY};
        part.insert("extreme".into(),Tensor::from_reals(apply(&taken(fill),&data.shape,steps,operation)?,shape.clone()));
    } else if matches!(operation,"any"|"all") {
        let result=apply(&taken(flag(operation=="all")),&data.shape,steps,operation)?;
        part.insert("flag".into(),Tensor::from_flags(result.iter().map(|v|*v!=0.0).collect(),shape.clone()));
    }
    part.insert("n".into(),Tensor::from_counts(n,shape));
    Ok(part)
}

pub fn result(mut part: Planes, operation: &str) -> Result<Planes,String> {
    let n=part.remove("n").ok_or("missing count")?;
    let counts=match &n.values { AnyBuffer::I64(v)=>v.as_slice().iter().map(|n|*n as u64).collect::<Vec<_>>(), _=>return Err("counts need int64".into()) };
    let values=match operation {
        "count"=>n.clone(), "sum"=>part.remove("total").ok_or("missing total")?, "min"|"max"=>part.remove("extreme").ok_or("missing extreme")?,
        "any"|"all"=>part.remove("flag").ok_or("missing flags")?,
        "std"=>Tensor::from_reals(part["m2"].reals()?.iter().zip(&counts).map(|(m,n)|if *n>0{(m / *n as f64).sqrt()}else{f64::NAN}).collect(),n.shape.clone()),
        "mean"=>Tensor::from_reals(part["mean"].reals()?.iter().zip(&counts).map(|(m,n)|if *n>0{*m}else{f64::NAN}).collect(),n.shape.clone()),
        _=>return Err("unknown statistic".into()),
    };
    let valid=Tensor::from_flags(counts.iter().enumerate().map(|(i,n)|*n>0&&match &values.values{
        AnyBuffer::F64(v)=>v.as_slice()[i].is_finite(),_=>true,
    }).collect(),n.shape.clone());
    let mut output=Planes::from([("values".into(),values),("valid".into(),valid)]);
    if operation=="mean" {
        if let Some(successes)=part.get("successes") {
            // A proportion: its trials, and the half-width of its Wilson
            // interval as the one symmetric uncertainty a publication keeps.
            let trials:Vec<f64>=counts.iter().map(|n|*n as f64).collect();
            let sigma=successes.reals()?.iter().zip(&trials).map(|(k,n)|statistics::proportion_uncertainty(*k,*n)).collect();
            output.insert("sigma".into(),Tensor::from_reals(sigma,n.shape.clone()));
            output.insert("trials".into(),Tensor::from_reals(trials,n.shape));
        } else {
            let stated=part.get("stated").map(Tensor::reals).transpose()?;
            let sigma=statistics::sem_from_centred(&part["m2"].reals()?,&counts,stated.as_deref());
            output.insert("sigma".into(),Tensor::from_reals(sigma,n.shape.clone()));
            output.insert("dof".into(),Tensor::from_reals(counts.iter().map(|n|statistics::sem_dof(*n)).collect(),n.shape));
        }
    }
    Ok(output)
}

/// One complete non-streaming statistic. The centred moments and the
/// sum/count estimate intentionally retain their established rounding order.
pub fn statistic(data:&Tensor,flags:&[bool],sigma:Option<&Tensor>,plans:&[Step],operation:&str,errors:bool)->Result<Planes,String>{
    let parts=measure(data,flags,sigma,plans,operation)?;
    let mut result=result(parts,operation)?;
    if operation=="mean" {
        let measured=measure(data,flags,None,plans,"sum")?;
        let sums=measured["total"].reals()?;let counts=measured["n"].reals()?;
        let values:Vec<f64>=sums.iter().zip(counts).map(|(s,n)|if n>0.0{*s/n}else{f64::NAN}).collect();
        let valid=result["valid"].flags()?.iter().zip(&values).map(|(v,x)|*v&&x.is_finite()).collect();
        result.insert("valid".into(),Tensor::from_flags(valid,result["values"].shape.clone()));
        result.insert("values".into(),Tensor::from_reals(values,result["values"].shape.clone()));
    }
    if !errors{result.remove("sigma");result.remove("dof");result.remove("trials");}
    Ok(result)
}
