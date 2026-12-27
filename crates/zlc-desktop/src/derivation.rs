//! Derived outputs have one Runtime owner. ROI follows latest; a fit is an
//! admitted plot result, not an independent subscriber solving every source shot.
use std::{collections::{BTreeMap,BTreeSet}, sync::{Arc,Weak,Mutex,atomic::{AtomicBool,Ordering}},time::{Duration,Instant}};
use serde_json::{Value,json};
use zlc_core::{schema::DatasetSchema,runtime::{Runtime,Read,ReadKind,PublicationKey,Generation,
    Declaration,Storage,Bundle,Input,Follower,FollowerTicket,Subscription,DeliveryPolicy,ReadMode,Start,RuntimeError}};
use zlc_core::store::Snapshot;
use zlc_plot::roi::RoiPlan;
use crate::panels::BindingAuthority;
use crate::science::{Drawing,HostRead};

/// What a document command leaves for the Runtime: ROI plans, fit outputs, removals.
pub type Effect = zlc_plot::document::Effect<HostRead>;

/// A panel's derived signals keep v2's spelling: `@logic/<panel>/roi_frame`,
/// `@logic/<panel>/roi_mean`, ... for its region, `@logic/<panel>/<parameter>` for its fit.
pub fn output_prefix(panel:&str)->String {format!("@logic/{panel}/")}

struct Output {
    runtime:Runtime,owner:String,prefix:String,generation:Option<Generation>,
    /// The follower whose runs of the source it answers; a fit, made of the picture shown, has none.
    follower:Option<FollowerTicket>,
    records:bool,definition:Value,schemas:BTreeMap<String,Arc<DatasetSchema>>,
    /// The read it answered last.
    last_source:Option<PublicationKey>,
}
/// Its run is of one run of its source and ends with it (`Runtime::begin_derived`): nobody here has to see that.
impl Output {
    fn new(runtime:&Runtime,owner:String,prefix:String,follower:Option<FollowerTicket>)->Self {
        Self {runtime:runtime.clone(),owner,prefix,generation:None,follower,
            records:false,definition:Value::Null,schemas:BTreeMap::new(),last_source:None}
    }
    /// `values` are what it publishes of `source`: with none its signals go, their names free again. False: the binding
    /// it was made for, or the run `source` is of, stands no more, and what it published stays as it is.
    fn publish(&mut self,source:&Read,values:BTreeMap<String,Snapshot>,records:bool,metadata:Value,
               authority:&BindingAuthority)->Result<bool,String> {
        let _span=crate::trace::span("derived.commit",||json!({"owner":self.owner,"source":crate::trace::key(source.key()),"records":records}));
        let allowed=authority.lock().unwrap_or_else(|error|error.into_inner());
        if !*allowed {return Ok(false);}
        if values.is_empty() {
            self.withdraw();
            self.last_source=Some(source.key().clone());
            return Ok(true);
        }
        let records=records || source.key().ordinal.is_none();
        let schemas=values.iter().map(|(name,data)|(name.clone(),data.schema().clone())).collect::<BTreeMap<_,_>>();
        let ended=self.generation.as_ref().is_some_and(|token|
            self.runtime.outcome(token).map_or(true,|outcome|outcome.is_some()));
        // Of another run of a source, or of a read answered before.
        let anew=self.last_source.as_ref().is_none_or(|last|last.signal!=source.key().signal
            || last.generation!=source.key().generation || last.revision>=source.key().revision);
        // A result cut from a history window keeps its generation while only its coordinates move (v2).
        let alike=self.records==records && self.definition==metadata && self.schemas.len()==schemas.len()
            && self.schemas.iter().zip(&schemas).all(|((name,pinned),(other,schema))|name==other && pinned.holds(schema));
        // A picture made again: its answer stands already, and whoever waits for the next hears of none.
        if alike && self.stands(source,&values) {return Ok(true);}
        if anew || !alike || self.generation.is_none() || ended {
            if let Some(token)=&self.generation {
                match self.runtime.seal(token,json!({"reason":"replaced"})) {
                    Ok(())|Err(RuntimeError::UnknownGeneration)=>{},Err(error)=>return Err(error.to_string()),
                }
            }
            let outputs=schemas.iter().map(|(name,schema)|Declaration {signal:format!("{}{}",self.prefix,name).into(),
                schema:schema.clone(),storage:if records {Storage::Snapshot}else{Storage::Latest}}).collect();
            self.generation=Some(match self.runtime.begin_derived(self.owner.clone(),outputs,metadata.clone(),source.key(),self.follower) {
                Ok(token)=>token,
                Err(RuntimeError::SourceSuperseded)=>{
                    // Another region, or another model: what stands is of the one before.
                    if let Some(token)=self.generation.as_ref().filter(|_|self.definition!=metadata) {let _=self.runtime.outdated(token);}
                    return Ok(false);
                }
                Err(error)=>return Err(error.to_string()),
            });
            self.schemas=schemas;self.records=records;self.definition=metadata.clone();
        }
        self.last_source=Some(source.key().clone());
        let inputs=values.into_iter().map(|(name,snapshot)| {
            let signal=format!("{}{}",self.prefix,name).into();
            if records {return Ok(Input::Dataset {signal,ordinal:source.key().ordinal,snapshot});}
            let part=snapshot.segments().next().filter(|part|snapshot.segment_count()==1
                && part.origin()==[0,0] && part.data().schema()==snapshot.schema())
                .ok_or("A sample output must contain one complete event block")?;
            Ok(Input::Event {signal,ordinal:source.key().ordinal.ok_or("A sample requires an actual source ordinal")?,
                data:part.data().clone(),origin:None,shot_time:source.anchor().shot_time()})
        }).collect::<Result<Vec<_>,String>>()?;
        // A history view has one current shot anchor, not N simultaneous roots.
        // What the derivation is, its run record says; an event adds nothing to it.
        let accepted=match self.runtime.commit(self.generation.as_ref().unwrap(),&Bundle {inputs,metadata:json!({}),parents:vec![source.anchor().clone()]}) {
            Ok(value)=>value,Err(RuntimeError::SourceSuperseded)=>return Ok(false),Err(error)=>return Err(error.to_string()),
        };
        crate::trace::point("derived.accepted",||json!({"owner":self.owner,"source":crate::trace::key(source.key()),
            "outputs":accepted.publications.iter().map(|event|crate::trace::key(event.key())).collect::<Vec<_>>()}));
        Ok(true)
    }
    /// Whether what it published last is `values`, made of `source`.
    fn stands(&self,source:&Read,values:&BTreeMap<String,Snapshot>)->bool {
        self.generation.as_ref().is_some_and(|run|values.iter().all(|(name,value)|
            self.runtime.read_latest(run,&format!("{}{name}",self.prefix)).is_ok_and(|last|
                last.event().parents.iter().any(|parent|parent.key==*source.key()) && match last.canonical() {
                    Some(whole)=>whole.same_data(value),
                    None=>last.data().zip(value.segments().next()).is_some_and(|(data,part)|data.same_data(part.data())),
                })))
    }
    fn seal(&self) {
        if let Some(token)=&self.generation {let _=self.runtime.seal(token,json!({}));}
    }
    /// Nothing came of `source`: it is answered all the same.
    fn answered(&mut self,source:&PublicationKey) {
        self.last_source=Some(source.clone());
        if let Some(token)=&self.generation {let _=self.runtime.answered(token,source);}
    }
    fn withdraw(&mut self) {
        if let Some(token)=self.generation.take() {let _=self.runtime.retire(&token);}
        self.schemas.clear();
    }
}
impl Drop for Output {
    fn drop(&mut self) {self.withdraw();}
}

/// A panel's region outputs, published under its own owner, of the runs `follower` hands over.
fn roi_output(runtime:&Runtime,panel:&str,follower:&Follower)->Output {Output::new(runtime,format!("{panel}/roi"),output_prefix(panel),Some(follower.ticket()))}

struct RoiWorker {cancel:Arc<AtomicBool>,follower:Weak<Follower>,worker:Option<std::thread::JoinHandle<Output>>}
impl RoiWorker {
    /// The panel's region derived from every new read of its source, over the source's runs: the
    /// outputs the board publishes (`published`, read at each answer; a change of it answers the
    /// last read again, v2 `configure_outputs`). A run of the source that ends is answered to its
    /// last read. `drawing` goes once `source` is answered.
    fn start(runtime:&Runtime,panel:String,source:Read,plan:Arc<RoiPlan>,metadata:Value,published:Arc<FitOutputs>,
             authority:BindingAuthority,report:Arc<dyn Fn(String)+Send+Sync>,notify:Arc<dyn Fn()+Send+Sync>,
             previous:Option<Output>,mut drawing:Option<Drawing>)->Result<Self,String> {
        let owner=format!("{panel}/roi");
        let mode=match source.kind() {ReadKind::Event(_)=>ReadMode::Event,ReadKind::Canonical(_)=>ReadMode::Dataset,
            ReadKind::Window(window)=>ReadMode::Window(window.width)};
        let follower=Arc::new(runtime.follow(source.key().signal.clone(),false,mode,DeliveryPolicy::Latest,Start::Current)
            .map_err(|error|error.to_string())?);
        let cancel=Arc::new(AtomicBool::new(false));let stopped=cancel.clone();let wake=Arc::downgrade(&follower);
        let source_schema=source.schema().clone();
        // What the region before this one made stands until this one has the next.
        let mut output=previous.unwrap_or_else(||roi_output(runtime,&panel,&follower));
        output.follower=Some(follower.ticket());
        let runtime=runtime.clone();
        // v2 routes a region's processor the newest source read at each display beat
        // (BoardScheduler.on_tick freezes the plane): one answer per base interval, on the newest read.
        let beat=Duration::from_millis(zlc_workbench::INTERVALS[0]);
        let worker=std::thread::Builder::new().name(format!("{owner}-processor")).spawn(move || {
            let result=(||->Result<(),String> {
                let mut initial=Some(source);
                let (mut last,mut answered,mut answered_at):(Option<Read>,Option<Vec<&str>>,Option<Instant>)=(None,None,None);
                // The newest source read not answered yet, waiting for the beat.
                let mut newest:Option<Read>=None;
                // The source's run it reads now, and the last one it has read to its end.
                let mut run:Option<Subscription>=None;
                // What the board publishes of it, as it is now.
                let publishes=||->Vec<&str> {
                    let published=published.published.lock().unwrap_or_else(|error|error.into_inner());
                    plan.outputs().iter().map(|(name,_)|*name).filter(|name|wanted(&published,&panel,name)).collect()
                };
                loop {
                    if stopped.load(Ordering::Acquire) || !*authority.lock().unwrap_or_else(|error|error.into_inner()) {return Ok(());}
                    // First answer the exact displayed read on which the box was
                    // drawn; only afterwards catch up to the latest publication.
                    let current=if let Some(read)=initial.take() {read} else {
                        drawing=None;
                        let due=answered_at.map_or(Duration::ZERO,|at|(at+beat).saturating_duration_since(Instant::now()));
                        let wait=if newest.is_some() {due} else {Duration::from_secs(3600)};
                        let came=match &run {
                            Some(events)=>events.next(wait).map(|came|came.map(|delivery|delivery.reads[0].clone())),
                            None=>match follower.next(wait) {Ok(Some(next))=>{run=Some(next);continue;} other=>other.map(|_|None)},
                        };
                        match came {
                            Ok(Some(read))=>{
                                if output.last_source.as_ref().is_some_and(|last|last.generation==read.key().generation && last.revision>=read.key().revision) {continue;}
                                newest=Some(read);
                                continue;
                            }
                            // The beat: the newest read is answered.
                            Ok(None) if newest.is_some() && answered_at.is_none_or(|at|at.elapsed()>=beat) => newest.take().expect("a newest read"),
                            // Woken: the published outputs may have changed; the last read is answered again.
                            Ok(None)=>match &last { Some(read) if newest.is_none() && answered!=Some(publishes())=>read.clone(), _=>continue },
                            // Its run ended: a read of it that waits is its last, and waits no longer. Then the run
                            // is let go of, and the source's pictures wait for no more of it.
                            Err(RuntimeError::Sealed|RuntimeError::UnknownGeneration)=>match newest.take() {
                                Some(read)=>read,
                                None=>{run=None;continue;}
                            },
                            Err(RuntimeError::Closed)=>return Ok(()),Err(error)=>return Err(error.to_string()),
                        }
                    };
                    // A window whose coordinates only moved keeps its plan (cut anew from them).
                    if !source_schema.holds(current.schema()) {notify();return Ok(());}
                    let wanted=publishes();
                    last=Some(current.clone());answered=Some(wanted.clone());answered_at=Some(Instant::now());
                    let _span=crate::trace::span("roi.apply",||json!({"owner":owner,"source":crate::trace::key(current.key())}));
                    // Native cut and reductions, no interpreter: every output in the plan's schemas.
                    let data=if wanted.is_empty() {BTreeMap::new()}
                        else {plan.derive(&current,&wanted).map_err(|error|format!("{}: {error}",error.kind.python_name()))?};
                    if stopped.load(Ordering::Acquire) {return Ok(());}
                    if !output.publish(&current,data,current.is_complete_dataset(),metadata.clone(),&authority)?
                        && !*authority.lock().unwrap_or_else(|error|error.into_inner()) {return Ok(());}
                }
            })();
            // A region that failed answers its source no more: its run leaves with its signals,
            // and with them its source's same-shot group (v2 withdraws a consumer that ends early).
            if let Err(error)=&result {
                let said=format!("{owner}: {error}");
                if let Some(drawing)=&drawing {drawing.failed(said.clone());}
                report(said);
                return roi_output(&runtime,&panel,&follower);
            }
            output.seal();output
        }).map_err(|error|error.to_string())?;
        Ok(Self {cancel,follower:wake,worker:Some(worker)})
    }
    fn finish(&mut self)->Result<Option<Output>,String> {
        self.cancel.store(true,Ordering::Release);
        if let Some(follower)=self.follower.upgrade() {let _=follower.wake();}
        self.worker.take().map(|worker|worker.join().map_err(|_|"ROI processor panicked".into())).transpose()
    }
}
impl Drop for RoiWorker {fn drop(&mut self) {if let Err(error)=self.finish() {eprintln!("Processor cleanup: {error}");}}}

/// Whether a panel publishes `name` (the board's `published_outputs`; absent = yes).
/// A panel's Edit, or a point review, publishes nothing: its frozen fit and ROI are its own.
fn wanted(published:&Value,panel:&str,name:&str)->bool {!crate::panels::is_edit(panel) && !crate::panels::is_review(panel) && published[panel][name]!=Value::Bool(false)}

/// A fit of a panel's: every parameter it gave of a read, for the panel as it was bound then.
struct Fit {source:Read,values:BTreeMap<String,Snapshot>,records:bool,metadata:Value,authority:BindingAuthority}
/// What stands of a panel's fits: the last one, and what the board publishes of it.
struct PanelFit {output:Output,standing:Option<Fit>}

struct FitOutputs {runtime:Runtime,outputs:Mutex<BTreeMap<String,PanelFit>>,published:Mutex<Value>}
impl FitOutputs {
    /// Its panel could not show `source`: a fit of an earlier read of the same run stands, one of another signal or run
    /// is of nothing the panel reads any more.
    fn unfitted(&self,panel:&str,source:&Read) {
        let mut outputs=self.outputs.lock().unwrap_or_else(|error|error.into_inner());
        let Some(PanelFit {output,..})=outputs.get_mut(panel) else{return;};
        let now=source.key();
        if output.last_source.as_ref().is_some_and(|last|last.generation==now.generation && last.signal==now.signal) {output.answered(now);}
        else {outputs.remove(panel);}
    }
    /// `output` publishes what the board does of `fit`.
    fn answer(&self,panel:&str,output:&mut Output,fit:&Fit)->Result<bool,String> {
        let values={
            let published=self.published.lock().unwrap_or_else(|error|error.into_inner());
            fit.values.iter().filter(|(name,_)|wanted(&published,panel,name)).map(|(name,value)|(name.clone(),value.clone())).collect()
        };
        output.publish(&fit.source,values,fit.records,fit.metadata.clone(),&fit.authority)
    }
    fn publish(&self,panel:&str,fit:Fit)->Result<bool,String> {
        let mut outputs=self.outputs.lock().unwrap_or_else(|error|error.into_inner());
        let PanelFit {output,standing}=outputs.entry(panel.into())
            .or_insert_with(||PanelFit {output:Output::new(&self.runtime,format!("{panel}/fit"),output_prefix(panel),None),standing:None});
        let accepted=self.answer(panel,output,&fit)?;
        if accepted {*standing=Some(fit);}
        Ok(accepted)
    }
    /// The board publishes others of the panels' outputs: each fit that stands is answered again with those.
    fn answer_again(&self)->Vec<String> {
        let mut outputs=self.outputs.lock().unwrap_or_else(|error|error.into_inner());
        outputs.iter_mut().filter_map(|(panel,PanelFit {output,standing})| {
            let fit=standing.as_ref()?;
            // Its panel may have had later reads, of which nothing came.
            let answered=output.last_source.clone();
            let result=self.answer(panel,output,fit);
            if let Some(answered)=answered {output.answered(&answered);}
            result.err().map(|error|format!("{panel}/fit: {error}"))
        }).collect()
    }
}

/// Admission-scoped bridge: numeric publish precedes raster; the same batch's
/// follower can read that exact result without another display beat.
pub struct FitPublisher {outputs:Arc<FitOutputs>,authorities:BTreeMap<String,BindingAuthority>,published:Mutex<BTreeSet<String>>}
impl zlc_plot::document::FitPublisher<HostRead> for FitPublisher {
    fn publish(&self,panel:&str,read:&HostRead,values:BTreeMap<String,Snapshot>,records:bool,metadata:Value)->Result<(),String> {
        let Some(authority)=self.authorities.get(panel) else{return Ok(());};
        let names=values.keys().map(|name|format!("{}{name}",output_prefix(panel))).collect::<Vec<_>>();
        if self.outputs.publish(panel,Fit {source:read.read.clone(),values,records,metadata,authority:authority.clone()})? {
            self.published.lock().unwrap_or_else(|error|error.into_inner()).extend(names);
        }
        Ok(())
    }
    fn unfitted(&self,panel:&str,read:&HostRead) {self.outputs.unfitted(panel,&read.read);}
    fn read(&self,signal:&str,window:usize,records:bool)->Result<Option<HostRead>,String> {
        if !self.published.lock().unwrap_or_else(|error|error.into_inner()).contains(signal) {return Ok(None);}
        let runtime=&self.outputs.runtime;
        let Some(source)=runtime.signals().into_iter().find(|source|source.signal.as_ref()==signal) else{return Ok(None);};
        let width=(source.history_capable && (window>1 || records)).then_some(window);
        let _lease=if width.is_some_and(|width|width>1) {Some(runtime.retain_history(&source.generation,signal,window)
            .map_err(|error|error.to_string())?)}else{None};
        let read=runtime.read_views(&[(source.generation,signal.into(),width)]).remove(0).map_err(|error|error.to_string())?;
        HostRead::new(read).map(Some)
    }
}

pub struct Derivations {runtime:Runtime,workers:BTreeMap<String,RoiWorker>,dependencies:BTreeMap<String,String>,
    fits:Arc<FitOutputs>,report:Arc<dyn Fn(String)+Send+Sync>,notify:Arc<dyn Fn()+Send+Sync>}
impl Derivations {
    pub fn new(runtime:Runtime,report:Arc<dyn Fn(String)+Send+Sync>,notify:Arc<dyn Fn()+Send+Sync>)->Self {
        Self {fits:Arc::new(FitOutputs{runtime:runtime.clone(),outputs:Mutex::new(BTreeMap::new()),published:Mutex::new(Value::Null)}),runtime,
            workers:BTreeMap::new(),dependencies:BTreeMap::new(),report,notify}
    }
    pub fn publisher(&self,authorities:BTreeMap<String,BindingAuthority>)->FitPublisher {
        FitPublisher{outputs:self.fits.clone(),authorities,published:Mutex::new(BTreeSet::new())}
    }
    /// The board's choice of which ROI/fit outputs each panel publishes.
    pub fn set_published(&self,published:&Value) {
        let mut held=self.fits.published.lock().unwrap_or_else(|error|error.into_inner());
        if *held==*published {return;}
        *held=published.clone();
        drop(held);
        // Each region and each fit answers again with what it now publishes.
        for worker in self.workers.values() {if let Some(follower)=worker.follower.upgrade() {let _=follower.wake();}}
        for error in self.fits.answer_again() {(self.report)(error);}
    }
    /// A panel's ROI reads `source`; refuse a chain of panels that reaches itself.
    fn dependency(&mut self,panel:&str,source:&str)->Result<(),String> {
        let producer=|signal:&str|signal.strip_prefix("@logic/").and_then(|rest|rest.rsplit_once('/')).map(|(producer,_)|producer.to_owned());
        let mut next=producer(source);
        while let Some(current)=next {
            if current==panel {return Err("A derived signal cannot depend on itself".into());}
            next=self.dependencies.get(&current).and_then(|input|producer(input));
        }
        self.dependencies.insert(panel.into(),source.into());Ok(())
    }
    /// `drawing`: the job `effect` is of, for a region to hold until it is answered.
    pub fn apply(&mut self,effect:Effect,authority:Option<BindingAuthority>,drawing:Option<Drawing>)->Result<(),String> {
        match effect {
            Effect::Remove{panel,output}=>{
                let owner=format!("{panel}/{output}");self.workers.remove(&owner);
                if output=="roi" {self.dependencies.remove(&panel);}
                if output=="fit" {self.fits.outputs.lock().unwrap_or_else(|error|error.into_inner()).remove(&panel);}
            },
            Effect::Roi{panel,source,plan,metadata}=>{
                let Some(authority)=authority else{return Ok(());};
                if !*authority.lock().unwrap_or_else(|error|error.into_inner()) {return Ok(());}
                let owner=format!("{panel}/roi");
                self.dependency(&panel,&source.read.key().signal)?;
                let previous=self.workers.remove(&owner).map(|mut worker|worker.finish()).transpose()?.flatten();
                let worker=RoiWorker::start(&self.runtime,panel,source.read,plan,metadata,self.fits.clone(),authority,self.report.clone(),self.notify.clone(),previous,drawing)?;
                self.workers.insert(owner,worker);
            },
            Effect::Fit{panel,source,values,records,metadata}=>{
                if let Some(authority)=authority {self.fits.publish(&panel,Fit {source:source.read,values,records,metadata,authority})?;}
            },
            // A region's meaning to its producer is the application's (Science routes it).
            Effect::Selection{..}=>{},
        }Ok(())
    }
    pub fn clear(&mut self) {self.workers.clear();self.dependencies.clear();self.fits.outputs.lock().unwrap_or_else(|error|error.into_inner()).clear();}
}

#[cfg(test)]
mod tests {
    use super::*;
    use zlc_core::dataset::DataBlock;
    use zlc_core::runtime::{SignalDescription,Standing};
    use zlc_core::schema::DomainRole;
    use zlc_plot::configuration::{NumericRange,RectangleRange,SelectorState,SelectorValue};
    use zlc_plot::host::fixtures::{event,image_schema,latest};
    use zlc_plot::kinds::{AxisDomain,AxisRef,PlotKind};
    use zlc_plot::projection::output::SelectionSubject;

    const MEAN:&str="@logic/panel-1/roi_mean";

    /// A region of a camera's image: what it derives from.
    fn region(runtime:&Runtime,run:&Generation)->Effect {
        let read=runtime.read_views(&[(run.clone(),"frames".into(),None)]).remove(0).unwrap();
        let axis=|name|Some(AxisRef::new(AxisDomain::CellData,name).unwrap());
        let subject=SelectionSubject {plot_kind:PlotKind::Image,x:axis("x"),y:axis("y"),x_coordinate_frame:Some("camera".into()),
            y_coordinate_frame:Some("camera".into()),scope:Vec::new(),source_window:None};
        let whole=RectangleRange {x:NumericRange::new(-0.5,2.5).unwrap(),y:NumericRange::new(-0.5,1.5).unwrap()};
        let selector=SelectorState::new(SelectorValue::Area(whole),1,None).unwrap();
        let plan=Arc::new(RoiPlan::for_region(read.schema(),&subject,&selector).unwrap().unwrap());
        Effect::Roi {panel:"panel-1".into(),source:HostRead::new(read).unwrap(),plan,metadata:json!({"operation":"coordinate-roi"})}
    }
    /// The region's mean once it is as `wanted`: the source's shot it is of, and whether its run has ended.
    fn mean(runtime:&Runtime,wanted:impl Fn(u64,bool)->bool)->SignalDescription {
        let deadline=Instant::now()+Duration::from_secs(10);
        loop {
            if let Some(info)=runtime.signals().into_iter().find(|info|&*info.signal==MEAN) {
                let shot=runtime.read_views(&[(info.generation.clone(),MEAN.into(),None)]).remove(0).ok().and_then(|read|read.key().ordinal);
                if shot.is_some_and(|shot|wanted(shot,info.sealed)) {return info;}
            }
            assert!(Instant::now()<deadline,"the region did not come to it: {:?}",runtime.signals().iter().map(|info|(info.signal.to_string(),info.published,info.sealed)).collect::<Vec<_>>());
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A run of the source is answered to its last shot, however soon after the one before it that
    /// comes, and the region's own run ends with it: who follows the region sees the end, and each
    /// later run of the source as a run of the region. An answer repeated after the end is no open run.
    #[test]
    fn a_region_ends_with_its_source_and_goes_on_with_the_next_run() {
        let runtime=Runtime::new();let schema=image_schema();
        let begin=||runtime.begin("camera",latest("frames",&schema),json!({})).unwrap();
        let shot=|run:&Generation,ordinal|{runtime.commit(run,&event(&schema,"frames",ordinal,Vec::new())).unwrap();};
        let mut regions=Derivations::new(runtime.clone(),Arc::new(|said|panic!("{said}")),Arc::new(||{}));
        let first=begin();shot(&first,1);
        regions.apply(region(&runtime,&first),Some(Arc::new(Mutex::new(true))),None).unwrap();
        let answer=mean(&runtime,|shot,_|shot==1);
        assert!(!answer.sealed,"its source goes on");
        shot(&first,2);runtime.seal(&first,json!({})).unwrap();
        let ended=mean(&runtime,|shot,sealed|shot==2 && sealed);
        assert_eq!(ended.generation.id(),answer.generation.id());
        // What the board publishes changes: the last shot is answered again, of a run that has ended.
        regions.set_published(&json!({"panel-1":{"roi_frame":false}}));
        let again=mean(&runtime,|shot,sealed|shot==2 && sealed && runtime.signals().iter().all(|info|&*info.signal!="@logic/panel-1/roi_frame"));
        assert_ne!(again.generation.id(),ended.generation.id());
        let second=begin();shot(&second,1);
        let next=mean(&runtime,|shot,sealed|shot==1 && !sealed);
        assert_ne!(next.generation.id(),again.generation.id());
        runtime.seal(&second,json!({})).unwrap();
        mean(&runtime,|shot,sealed|shot==1 && sealed);
    }

    /// A job is done once its region has answered the picture it was drawn on, or could not: whoever asked for it hears why.
    #[test]
    fn a_job_is_done_once_its_region_has_answered_or_failed() {
        let runtime=Runtime::new();
        let picture=|owner:&str,signal:&str,schema:Arc<DatasetSchema>| {
            let run=runtime.begin(owner,latest(signal,&schema),json!({})).unwrap();
            runtime.commit(&run,&event(&schema,signal,1,Vec::new())).unwrap();
            run
        };
        let mut regions=Derivations::new(runtime.clone(),Arc::new(|_|{}),Arc::new(||{}));
        let mut made=|effect:Effect| {
            let (tell,told)=std::sync::mpsc::channel();
            let job=crate::science::Making::new(move|failed|{let _=tell.send(failed);});
            regions.apply(effect,Some(Arc::new(Mutex::new(true))),Some(job)).unwrap();
            told.recv_timeout(Duration::from_secs(10)).expect("it is done")
        };
        let camera=picture("camera","frames",image_schema());
        assert_eq!(made(region(&runtime,&camera)),None);
        assert!(runtime.signals().iter().any(|info|&*info.signal==MEAN && info.published));
        // It is cut from a picture of another layout than it was planned for.
        let other=picture("other","sites",zlc_plot::host::fixtures::status_schema());
        let Effect::Roi {panel,plan,metadata,..}=region(&runtime,&camera) else {unreachable!()};
        let source=HostRead::new(runtime.read_views(&[(other,"sites".into(),None)]).remove(0).unwrap()).unwrap();
        let failed=made(Effect::Roi {panel,source,plan,metadata}).expect("it could not");
        assert!(failed.starts_with("panel-1/roi: "),"{failed}");
    }

    /// A region changed just as its source starts anew is of nothing yet: what the one before it made stays on the
    /// board, and whoever asks for the region's is told that it is still to be made, until the new run has a shot.
    #[test]
    fn a_region_changed_as_its_source_starts_anew_is_still_to_be_made() {
        let runtime=Runtime::new();let schema=image_schema();
        let begin=||runtime.begin("camera",latest("frames",&schema),json!({})).unwrap();
        let shot=|run:&Generation,ordinal|{runtime.commit(run,&event(&schema,"frames",ordinal,Vec::new())).unwrap();};
        let mut regions=Derivations::new(runtime.clone(),Arc::new(|said|panic!("{said}")),Arc::new(||{}));
        let (first,allowed)=(begin(),||Some(Arc::new(Mutex::new(true))));
        shot(&first,1);
        regions.apply(region(&runtime,&first),allowed(),None).unwrap();
        let before=mean(&runtime,|shot,_|shot==1);
        let Effect::Roi {panel,source,plan,..}=region(&runtime,&first) else {unreachable!()};
        runtime.seal(&first,json!({})).unwrap();
        let second=begin();
        let (tell,told)=std::sync::mpsc::channel();
        let job=crate::science::Making::new(move|failed|{let _=tell.send(failed);});
        regions.apply(Effect::Roi {panel,source,plan,metadata:json!({"operation":"another"})},allowed(),Some(job)).unwrap();
        assert_eq!(told.recv_timeout(Duration::from_secs(10)).expect("it is done"),None);
        assert_eq!((mean(&runtime,|_,_|true).generation.id(),runtime.standing(MEAN)),(before.generation.id(),Standing::Owed));
        shot(&second,7);
        mean(&runtime,|shot,sealed|shot==7 && !sealed);
        assert_eq!(runtime.standing(MEAN),Standing::Open);
    }

    /// A region whose source starts again in another layout derives nothing of that, and the picture waits for it no more.
    #[test]
    fn a_picture_goes_on_whose_layout_changed_under_its_region() {
        let runtime=Runtime::new();
        let begin=|schema:Arc<DatasetSchema>| {
            let run=runtime.begin("camera",latest("frames",&schema),json!({})).unwrap();
            runtime.commit(&run,&event(&schema,"frames",1,Vec::new())).unwrap();
            run
        };
        let (told,changed)=std::sync::mpsc::channel();let told=Mutex::new(told);
        let mut regions=Derivations::new(runtime.clone(),Arc::new(|said|panic!("{said}")),Arc::new(move||{let _=told.lock().unwrap().send(());}));
        let first=begin(image_schema());
        regions.apply(region(&runtime,&first),Some(Arc::new(Mutex::new(true))),None).unwrap();
        mean(&runtime,|shot,_|shot==1);
        let mut board=crate::panels::Panels::new();
        board.add(&runtime,"frames","image").unwrap();board.add(&runtime,MEAN,"curve").unwrap();
        let mut shown=|| {
            board.sync_generations(&runtime);
            board.capture(&runtime,&json!({}),&json!({"panels":[],"plot_kinds":[]}),&Default::default()).remove(0).read.map(|read|read.key().generation)
        };
        assert_eq!(shown(),Some(first.id()));
        runtime.seal(&first,json!({})).unwrap();
        let second=begin(zlc_plot::host::fixtures::status_schema());
        changed.recv_timeout(Duration::from_secs(10)).expect("the window plans it anew");
        let deadline=Instant::now()+Duration::from_secs(10);
        while shown()!=Some(second.id()) {assert!(Instant::now()<deadline,"the picture stands still");std::thread::sleep(Duration::from_millis(1));}
    }

    /// A panel that fits two parameters to a camera's pictures.
    struct Fitted {runtime:Runtime,fits:Derivations,authority:BindingAuthority}
    /// One picture, and what its panel can make of it.
    type Shot=(HostRead,BTreeMap<String,Snapshot>);
    impl Fitted {
        fn new()->Self {
            let runtime=Runtime::new();
            Self {fits:Derivations::new(runtime.clone(),Arc::new(|said|panic!("{said}")),Arc::new(||{})),runtime,authority:Arc::new(Mutex::new(true))}
        }
        fn begin(&self)->Generation {self.runtime.begin("camera",latest("frames",&image_schema()),json!({})).unwrap()}
        fn shot(&self,run:&Generation,ordinal:u64)->Shot {
            self.runtime.commit(run,&event(&image_schema(),"frames",ordinal,Vec::new())).unwrap();
            let Effect::Roi {source,plan,..}=region(&self.runtime,run) else {unreachable!()};
            let made=plan.derive(&source.read,&["roi_mean","roi_sum"]).unwrap();
            (source,made)
        }
        fn publisher(&self)->FitPublisher {self.fits.publisher([("panel-1".to_owned(),self.authority.clone())].into())}
        fn fit(&self,(read,made):&Shot) {
            use zlc_plot::document::FitPublisher as _;
            let values=[("center","roi_mean"),("width","roi_sum")].map(|(name,of)|(name.to_owned(),made[of].clone())).into();
            self.publisher().publish("panel-1",read,values,false,json!({"operation":"plot-fit"})).unwrap();
        }
        fn cannot_show(&self,(read,_):&Shot) {
            use zlc_plot::document::FitPublisher as _;
            self.publisher().unfitted("panel-1",read);
        }
        /// What stands of it: each parameter with the shot it is of and whether its run has ended.
        fn stands(&self)->Vec<(&'static str,u64,bool)> {
            ["center","width"].into_iter().filter_map(|name| {
                let info=self.runtime.signals().into_iter().find(|info|info.signal.strip_prefix("@logic/panel-1/")==Some(name))?;
                let last=self.runtime.read_latest(&info.generation,&info.signal).unwrap();
                Some((name,last.event().parents[0].key.ordinal.unwrap(),info.sealed))
            }).collect()
        }
        fn run(&self)->Option<zlc_core::runtime::GenerationId> {
            self.runtime.signals().into_iter().find(|info|&*info.signal=="@logic/panel-1/center").map(|info|info.generation.id())
        }
    }
    fn both(shot:u64,ended:bool)->Vec<(&'static str,u64,bool)> {vec![("center",shot,ended),("width",shot,ended)]}

    /// A fit ends with the run it is of and stands until its panel has the next one, as a region does: who waits for it
    /// finds it. A run its panel cannot show leaves none.
    #[test]
    fn a_fit_stands_until_its_panel_has_the_next() {
        use Standing::{Open,Owed,Settled};
        let panel=Fitted::new();
        // What stands, and whether it is the last until something begins anew.
        let stands=||(panel.stands(),panel.runtime.standing("@logic/panel-1/center"));
        let first=panel.begin();
        panel.fit(&panel.shot(&first,1));
        assert_eq!(stands(),(both(1,false),Open),"its source goes on");
        panel.cannot_show(&panel.shot(&first,2));
        assert_eq!(stands(),(both(1,false),Open),"one shot its panel could not show");
        let (third,last)=(panel.shot(&first,3),panel.shot(&first,4));
        panel.runtime.seal(&first,json!({})).unwrap();
        panel.fit(&third);
        assert_eq!(stands(),(both(3,false),Owed),"its source has ended, with a shot not answered yet");
        panel.fit(&last);
        assert_eq!(stands(),(both(4,true),Settled));
        // The next run, which ends after its last shot is answered: no other picture need come.
        let second=panel.begin();
        assert_eq!(stands(),(both(4,true),Open),"the one before stands until the next is made");
        panel.fit(&panel.shot(&second,1));
        panel.runtime.seal(&second,json!({})).unwrap();
        assert_eq!(stands(),(both(1,true),Settled));
        // One whose last shot its panel cannot show ends all the same.
        let third=panel.begin();
        panel.fit(&panel.shot(&third,1));
        let last=panel.shot(&third,2);
        panel.runtime.seal(&third,json!({})).unwrap();
        panel.cannot_show(&last);
        assert_eq!(stands(),(both(1,true),Settled));
        panel.cannot_show(&panel.shot(&panel.begin(),1));
        assert_eq!(stands(),(Vec::new(),Settled),"none can be made");
    }

    /// The board's choice of a fit's outputs holds at once, for the fit that stands: nothing has to be drawn for it. What
    /// it publishes then ends with its source like any fit of it.
    #[test]
    fn a_fit_is_answered_again_when_the_board_publishes_others_of_it() {
        let panel=Fitted::new();
        let choose=|choice:Value| {panel.fits.set_published(&json!({"panel-1":choice}));panel.stands()};
        let camera=panel.begin();
        panel.fit(&panel.shot(&camera,1));
        let run=panel.run();
        // Another panel's choice, and an answer refused because the panel was bound anew, change nothing of it.
        panel.fits.set_published(&json!({"panel-2":{"center":false}}));
        *panel.authority.lock().unwrap()=false;
        let last=panel.shot(&camera,2);
        panel.fit(&last);
        assert_eq!((panel.run(),panel.stands()),(run,both(1,false)));
        *panel.authority.lock().unwrap()=true;
        assert_eq!(choose(json!({"width":false})),[("center",1,false)]);
        // The camera's last shot its panel cannot show.
        panel.cannot_show(&last);
        panel.runtime.seal(&camera,json!({})).unwrap();
        assert_eq!(panel.stands(),[("center",1,true)]);
        assert_eq!(choose(json!({"center":false})),[("width",1,true)]);
        assert_eq!(choose(json!({"center":false,"width":false})),[]);
        assert_eq!(choose(Value::Null),both(1,true));
        // Of a run that has been replaced no other is made: it stands until its panel has the next, which is as the board has it.
        let next=panel.begin();
        assert_eq!(choose(json!({"width":false})),both(1,true));
        panel.fit(&panel.shot(&next,5));
        assert_eq!(panel.stands(),[("center",5,false)]);
    }

    /// A picture made again of a read, with the answer that stands of it, begins no run of the fit: a Viewer, drawn again
    /// for each run of what its panels derive, would be drawn for ever. Another answer to that read does.
    #[test]
    fn the_same_answer_to_the_same_read_begins_no_run() {
        let panel=Fitted::new();
        let camera=panel.begin();
        let (read,mut made)=panel.shot(&camera,1);
        // One that did not converge: a NaN is the same answer too.
        let none=DataBlock::new(made["roi_mean"].schema().clone(),zlc_core::OwnedBuffer::from_vec(vec![f64::NAN;made["roi_mean"].schema().value_len()]).into(),
            zlc_core::dataset::Validity::Uniform(false),None).unwrap();
        let extent=[none.schema().domain(DomainRole::Repeat).size(),none.schema().domain(DomainRole::Point).size()];
        let none=zlc_core::store::DatasetStore::new(none.schema().clone()).commit(vec![zlc_core::store::Placement::new([0,0],extent,none).unwrap()]).unwrap();
        made.insert("roi_sum".into(),none.clone());
        let shot=(read,made);
        panel.fit(&shot);
        let run=panel.run();
        for ended in [false,true] {
            if ended {panel.runtime.seal(&camera,json!({})).unwrap();}
            panel.fit(&shot);
            assert_eq!((panel.run(),panel.stands()),(run,both(1,ended)));
        }
        let (read,mut made)=shot;
        made.insert("roi_mean".into(),none);
        panel.fit(&(read,made));
        assert_ne!(panel.run(),run);
        assert_eq!(panel.stands(),both(1,true));
    }
}
