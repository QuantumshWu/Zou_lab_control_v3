//! Scientific kernels are usable with typed values, without service messages.
use zlc_core::{AnyBuffer,DType,OwnedBuffer};
use zlc_core::scientific::{Tensor,binary,transform};
use zlc_core::scientific::groups::{Group,GroupConfig,GroupFeed};
use zlc_core::scientific::reduce::{self,Step};

#[test]
fn typed_accumulator_keeps_event_order_and_partial_group_uncertainty(){
    let mut group=Group::new(GroupConfig{operation:"mean".into(),domain:0,spanning:true,every:2,
        counts_r:vec![1],counts_p:vec![1],source_points:1,output_points:1,lines:None,steps:None}).unwrap();
    let feed=|ordinal,values|GroupFeed{data:Tensor::from_reals(values,vec![1,1,2]),flags:vec![true,true],sigma:None,
        rows:vec![0],points:vec![0],plans:vec![],ordinal};
    assert!(group.feed(feed(0,vec![1.0,2.0])).unwrap().is_empty());
    let chunks=group.feed(feed(1,vec![3.0,4.0])).unwrap();
    assert_eq!(chunks.len(),1);assert_eq!(chunks[0].rows,[0]);assert_eq!(chunks[0].columns,[0]);
    assert_eq!(chunks[0].planes["values"].reals().unwrap(),[2.0,3.0]);
    assert_eq!(chunks[0].planes["sigma"].reals().unwrap(),[1.0,1.0]);
    assert!(group.feed(feed(2,vec![5.0,6.0])).unwrap().is_empty());
    let partial=group.finish().unwrap();assert_eq!(partial[0].rows,[1]);
    assert_eq!(partial[0].planes["values"].reals().unwrap(),[5.0,6.0]);
    assert!(partial[0].planes["sigma"].reals().unwrap().iter().all(|v|v.is_nan()));
    assert_eq!(group.state().open_groups,0);
}

#[test]
fn typed_selection_and_integer_arithmetic_preserve_wide_bits(){
    let tensor=Tensor{values:OwnedBuffer::from_vec(vec![u64::MAX,9_007_199_254_740_993]).into(),shape:vec![2]};
    let selected=transform::selected(vec![Some(tensor)],&[transform::SelectionStep{axis:0,indexes:vec![1,0],drop:false}],false).unwrap();
    let selected=selected.into_iter().next().unwrap().unwrap();
    let output=binary::apply(binary::Request{left:binary::Input::Tensor(selected),right:binary::Input::Tensor(Tensor{
        values:OwnedBuffer::from_vec(vec![1u64,1]).into(),shape:vec![2]}),shape:vec![2],valid:None,
        operation:"+".into(),compute_dtype:DType::U64,dtype:DType::U64}).unwrap();
    let AnyBuffer::U64(values)=output.values.values else{panic!("integer result was widened")};
    assert_eq!(values.as_slice(),[9_007_199_254_740_994,0]);
    assert_eq!(output.valid.flags().unwrap(),[true,true]);
}

/// A reduction by codes along one axis and over another whole: each sample goes to the row its code names.
#[test]
fn samples_go_where_the_steps_of_a_reduction_send_them(){
    // Four shots of one point, two sites, three pixels; shots 0 and 2 are one group, 1 and 3 the other.
    let values=Tensor::from_reals((0..24).map(f64::from).collect(),vec![4,1,2,3]);
    let mut flags=vec![true;24];flags[1]=false;
    let steps=[Step::Mapped{axis:0,codes:vec![1,0,1,0],size:2},Step::Dense{axes:vec![3],expand:false,shape:vec![],kept_positions:vec![]}];
    let told=|operation:&str|{let planes=reduce::statistic(&values,&flags,None,&steps,operation,false).unwrap();
        assert_eq!(planes["values"].shape,[2,1,2]);planes["values"].reals().unwrap()};
    assert_eq!(told("count"),[6.0,6.0,5.0,6.0]);
    assert_eq!(told("sum"),[78.0,96.0,41.0,60.0]);
    assert_eq!(told("mean"),[13.0,16.0,8.2,10.0]);
    assert_eq!(told("max"),[20.0,23.0,14.0,17.0]);
}
