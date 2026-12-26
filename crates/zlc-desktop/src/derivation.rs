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
impl Output {
    fn new(runtime:&Runtime,owner:String,prefix:String,follower:Option<FollowerTicket>)->Self {
        Self {runtime:runtime.clone(),owner,prefix,generation:None,follower,
            records:false,definition:Value::Null,schemas:BTreeMap::new(),last_source:None}
    }
    fn publish(&mut self,source:&Read,values:BTreeMap<String,Snapshot>,records:bool,metadata:Value,
               authority:&BindingAuthority)->Result<bool,String> {
        let _span=crate::trace::span("derived.commit",||json!({"owner":self.owner,"source":crate::trace::key(source.key()),"records":records}));
        let allowed=authority.lock().unwrap_or_else(|error|error.into_inner());
        if !*allowed {return Ok(false);}
        let records=records || source.key().ordinal.is_none();
        let schemas=values.iter().map(|(name,data)|(name.clone(),data.schema().clone())).collect::<BTreeMap<_,_>>();
        let ended=self.generation.as_ref().is_some_and(|token|
            self.runtime.outcome(token).map_or(true,|outcome|outcome.is_some()));
        // Of another run of a source, or of a read answered before.
        let anew=self.last_source.as_ref().is_none_or(|last|last.signal!=source.key().signal
            || last.generation!=source.key().generation || last.revision>=source.key().revision);
        // A result cut from a history window keeps its generation while only its coordinates move (v2).
        let held=self.schemas.len()==schemas.len() && self.schemas.iter().zip(&schemas)
            .all(|((name,pinned),(other,schema))|name==other && pinned.holds(schema));
        if anew || !held || self.records!=records || self.definition!=metadata || self.generation.is_none() || ended {
            if let Some(token)=&self.generation {
                match self.runtime.seal(token,json!({"reason":"replaced"})) {
                    Ok(())|Err(RuntimeError::UnknownGeneration)=>{},Err(error)=>return Err(error.to_string()),
                }
            }
            let outputs=schemas.iter().map(|(name,schema)|Declaration {signal:format!("{}{}",self.prefix,name).into(),
                schema:schema.clone(),storage:if records {Storage::Snapshot}else{Storage::Latest}}).collect();
            self.generation=Some(match self.runtime.begin_derived(self.owner.clone(),outputs,metadata.clone(),source.key(),self.follower) {
                Ok(token)=>token,Err(RuntimeError::SourceSuperseded)=>return Ok(false),Err(error)=>return Err(error.to_string()),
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
    fn seal(&self) {
        if let Some(token)=&self.generation {let _=self.runtime.seal(token,json!({}));}
    }
    /// It ends with the run it is of: once nothing is to follow the read it answered last.
    fn end_with_source(&self) {
        if self.last_source.as_ref().is_some_and(|last|self.runtime.is_last(last)) {self.seal();}
    }
}
impl Drop for Output {
    fn drop(&mut self) {if let Some(token)=self.generation.take() {let _=self.runtime.retire(&token);}}
}

/// A panel's region outputs, published under its own owner, of the runs `follower` hands over.
fn roi_output(runtime:&Runtime,panel:&str,follower:&Follower)->Output {Output::new(runtime,format!("{panel}/roi"),output_prefix(panel),Some(follower.ticket()))}

struct RoiWorker {cancel:Arc<AtomicBool>,follower:Weak<Follower>,worker:Option<std::thread::JoinHandle<Output>>}
impl RoiWorker {
    /// The panel's region derived from every new read of its source, over the source's runs: the
    /// outputs the board publishes (`published`, read at each answer; a change of it answers the
    /// last read again, v2 `configure_outputs`). A run of the source that ends is answered to its
    /// last read, and what was derived from it ends then too. `drawing` goes once `source` is answered.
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
                                None=>{output.end_with_source();run=None;continue;}
                            },
                            Err(RuntimeError::Closed)=>return Ok(()),Err(error)=>return Err(error.to_string()),
                        }
                    };
                    // A window whose coordinates only moved keeps its plan (cut anew from them).
                    if !source_schema.holds(current.schema()) {notify();return Ok(());}
                    let wanted=publishes();
                    last=Some(current.clone());answered=Some(wanted.clone());answered_at=Some(Instant::now());
                    // Nothing published: the region's signals go (their names are free again).
                    if wanted.is_empty() {output=roi_output(&runtime,&panel,&follower);continue;}
                    let _span=crate::trace::span("roi.apply",||json!({"owner":owner,"source":crate::trace::key(current.key())}));
                    // Native cut and reductions, no interpreter: every output in the plan's schemas.
                    let data=plan.derive(&current,&wanted).map_err(|error|format!("{}: {error}",error.kind.python_name()))?;
                    if stopped.load(Ordering::Acquire) {return Ok(());}
                    if !output.publish(&current,data,current.is_complete_dataset(),metadata.clone(),&authority)?
                        && !*authority.lock().unwrap_or_else(|error|error.into_inner()) {return Ok(());}
                    output.end_with_source();
                }
            })();
            // A region that failed answers its source no more: its run leaves with its signals,
            // and with them its source's same-shot group (v2 withdraws a consumer that ends early).
            if let Err(error)=&result {report(format!("{owner}: {error}"));return roi_output(&runtime,&panel,&follower);}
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

struct FitOutputs {runtime:Runtime,outputs:Mutex<BTreeMap<String,Output>>,published:Mutex<Value>}
impl FitOutputs {
    /// The runs the fits are of may have ended, or been replaced. Like a region, a fit stands until its panel has made
    /// the next one.
    fn sync_sources(&self) {
        for output in self.outputs.lock().unwrap_or_else(|error|error.into_inner()).values() {output.end_with_source();}
    }
    /// Its panel answered `source` with no fit: one of an earlier read of the same run stands, one of another run is of
    /// nothing the panel reads any more.
    fn unfitted(&self,panel:&str,source:&Read) {
        let mut outputs=self.outputs.lock().unwrap_or_else(|error|error.into_inner());
        let Some(output)=outputs.get_mut(panel) else{return;};
        if output.last_source.as_ref().is_some_and(|last|last.generation!=source.key().generation) {outputs.remove(panel);return;}
        output.last_source=Some(source.key().clone());
        output.end_with_source();
    }
    fn publish(&self,panel:&str,source:&Read,mut values:BTreeMap<String,Snapshot>,records:bool,metadata:Value,
               authority:&BindingAuthority)->Result<bool,String> {
        let mut outputs=self.outputs.lock().unwrap_or_else(|error|error.into_inner());
        {
            let published=self.published.lock().unwrap_or_else(|error|error.into_inner());
            values.retain(|name,_|wanted(&published,panel,name));
        }
        // Nothing this panel publishes: its fit signals go away.
        if values.is_empty() {outputs.remove(panel);return Ok(false);}
        let output=outputs.entry(panel.into()).or_insert_with(||Output::new(&self.runtime,format!("{panel}/fit"),output_prefix(panel),None));
        let accepted=output.publish(source,values,records,metadata,authority)?;
        output.end_with_source();
        Ok(accepted)
    }
}

/// Admission-scoped bridge: numeric publish precedes raster; the same batch's
/// follower can read that exact result without another display beat.
pub struct FitPublisher {outputs:Arc<FitOutputs>,authorities:BTreeMap<String,BindingAuthority>,published:Mutex<BTreeSet<String>>}
impl zlc_plot::document::FitPublisher<HostRead> for FitPublisher {
    fn publish(&self,panel:&str,read:&HostRead,values:BTreeMap<String,Snapshot>,records:bool,metadata:Value)->Result<(),String> {
        let Some(authority)=self.authorities.get(panel) else{return Ok(());};
        let names=values.keys().map(|name|format!("{}{name}",output_prefix(panel))).collect::<Vec<_>>();
        if self.outputs.publish(panel,&read.read,values,records,metadata,authority)? {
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
    pub fn sync_sources(&self) {self.fits.sync_sources();}
    /// The board's choice of which ROI/fit outputs each panel publishes.
    pub fn set_published(&self,published:&Value) {
        let mut held=self.fits.published.lock().unwrap_or_else(|error|error.into_inner());
        if *held==*published {return;}
        *held=published.clone();
        drop(held);
        // Each region answers again with what it now publishes.
        for worker in self.workers.values() {if let Some(follower)=worker.follower.upgrade() {let _=follower.wake();}}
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
                if let Some(authority)=authority {self.fits.publish(&panel,&source.read,values,records,metadata,&authority)?;}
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
    use zlc_core::runtime::SignalDescription;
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
        // The drawing it is made in is done once it has answered that shot.
        let drawing:Drawing=Arc::new(());let held=Arc::downgrade(&drawing);
        regions.apply(region(&runtime,&first),Some(Arc::new(Mutex::new(true))),Some(drawing)).unwrap();
        let deadline=Instant::now()+Duration::from_secs(10);
        while held.strong_count()>0 {assert!(Instant::now()<deadline);std::thread::yield_now();}
        assert!(runtime.signals().iter().any(|info|&*info.signal==MEAN && info.published));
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

    /// A fit ends with the run it is of and stands until its panel has the next one, as a region does: who waits for it
    /// finds it. A run its panel cannot show leaves none.
    #[test]
    fn a_fit_stands_until_its_panel_has_the_next() {
        use zlc_plot::document::FitPublisher as _;
        const FIT:&str="@logic/panel-1/center";
        let runtime=Runtime::new();let schema=image_schema();
        let begin=||runtime.begin("camera",latest("frames",&schema),json!({})).unwrap();
        let fits=Derivations::new(runtime.clone(),Arc::new(|said|panic!("{said}")),Arc::new(||{}));
        let publisher=fits.publisher([("panel-1".to_owned(),Arc::new(Mutex::new(true)) as BindingAuthority)].into());
        let shot=|run:&Generation,ordinal| {
            runtime.commit(run,&event(&schema,"frames",ordinal,Vec::new())).unwrap();
            region(&runtime,run)
        };
        let answer=|shot:Effect,fitted:bool| {
            let Effect::Roi {source,plan,..}=shot else {unreachable!()};
            if !fitted {return publisher.unfitted("panel-1",&source);}
            let value=plan.derive(&source.read,&["roi_mean"]).unwrap().remove("roi_mean").unwrap();
            publisher.publish("panel-1",&source,[("center".to_owned(),value)].into(),false,json!({"operation":"plot-fit"})).unwrap();
        };
        // Whether it stands and has ended, and whether it is the last until something begins anew.
        let stands=||(runtime.signals().iter().find(|info|&*info.signal==FIT).map(|info|info.sealed),runtime.settled(FIT));
        let first=begin();
        answer(shot(&first,1),true);
        assert_eq!(stands(),(Some(false),false),"its source goes on");
        answer(shot(&first,2),false);
        assert_eq!(stands(),(Some(false),false),"one shot its panel could not show");
        let (third,last)=(shot(&first,3),shot(&first,4));
        runtime.seal(&first,json!({})).unwrap();
        answer(third,true);
        assert_eq!(stands(),(Some(false),false),"its source has ended, with a shot not answered yet");
        answer(last,true);
        assert_eq!(stands(),(Some(true),true));
        // The next run, which ends after its last shot is answered: the next picture tells.
        let second=begin();
        assert_eq!(stands(),(Some(true),false),"the one before stands until the next is made");
        answer(shot(&second,1),true);
        runtime.seal(&second,json!({})).unwrap();
        fits.sync_sources();
        assert_eq!(stands(),(Some(true),true));
        // One whose last shot its panel cannot show ends all the same.
        let third=begin();
        answer(shot(&third,1),true);
        let last=shot(&third,2);
        runtime.seal(&third,json!({})).unwrap();
        answer(last,false);
        assert_eq!(stands(),(Some(true),true));
        answer(shot(&begin(),1),false);
        assert_eq!(stands(),(None,true),"none can be made");
    }
}
