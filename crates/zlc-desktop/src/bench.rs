//! This computer on the bench fabric (crates/zlc-fabric): the devices it
//! publishes (the Device Manager's Remote switch) and the devices of other
//! computers it opens as `remote.device` rows. No key: as v2's fabric, a
//! computer is reachable only while Remote is on for one of its devices.
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use zlc_fabric::{Link, Publisher};
use zlc_plugin_host::{CallError, Endpoint, ErrorKind, PluginHost, Registry};

/// A fabric line for a device's log: (instance, line).
pub type Note = Arc<dyn Fn(&str, &str) + Send + Sync>;

struct Inner {
    bench: zlc_fabric::Bench,
    /// Shared out of the lock: a withdrawal waits on the device, the state never does.
    publisher: Mutex<Option<Arc<Publisher>>>,
    note: Note,
    /// Clients of another computer's own server, watched on the fabric: instance -> link.
    watches: Mutex<BTreeMap<String, Link>>,
}

#[derive(Clone)]
pub struct Bench(Arc<Inner>);

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) }

impl Bench {
    pub fn new(note: Note) -> Bench {
        Bench(Arc::new(Inner { bench: zlc_fabric::Bench::new(), publisher: Mutex::new(None), note, watches: Mutex::default() }))
    }

    fn bench(&self) -> zlc_fabric::Bench { self.0.bench.clone() }

    /// Open a `remote.device` row: dial, attach, and admit it into `host` as
    /// `instance`; its working point carries the publisher's type.
    pub fn open(&self, host: &PluginHost, instance: &str, parameters: &Value) -> Result<Value, CallError> {
        let invalid = |message: &str| CallError::new(ErrorKind::Invalid, message);
        let address = parameters["host"].as_str().map(str::trim).filter(|host| !host.is_empty()).ok_or_else(|| invalid("Fabric host is required"))?;
        let port = parameters["port"].as_u64().and_then(|port| u16::try_from(port).ok()).unwrap_or(zlc_fabric::DEFAULT_PORT);
        let published = parameters["instance_id"].as_str().map(str::trim).filter(|id| !id.is_empty()).ok_or_else(|| invalid("Published instance is required"))?;
        let (link, attached) = Link::open(address, port, published, self.bench(), host.registry().clone()).map_err(|error| CallError::new(ErrorKind::Failed, error))?;
        let mut point = json!({"tunable": attached.tunable, "snapshot": attached.snapshot, "device_info": attached.device_info,
            "snapshot_unavailable": attached.snapshot.is_none().then_some("the publisher does not advertise snapshots; update the publishing computer"),
            "reads": attached.reads, "descriptor": crate::workbench_host::descriptor(&attached.descriptor),
            "remote": {"host": address, "port": port, "instance_id": published, "publisher": attached.publisher, "role": attached.role,
                       "type_id": attached.descriptor.type_id, "label": attached.descriptor.label}});
        // Its instrument is not there now (`Workbench::device_opened`).
        if let Some(reason) = &attached.away { point[zlc_workbench::AWAY] = json!(reason); }
        // What it says for itself (an SLM Editor's draft, its log) is this core's to hear, as a local device's.
        let (told, local) = (host.clone(), instance.to_owned());
        link.on_event(move |op, params, lends| told.remote_event(&local, op, params, lends));
        if let Err(error) = host.attach(instance, attached.descriptor, Arc::new(link.clone()), attached.tunable, attached.snapshot.unwrap_or(false), attached.reads,
                                        attached.device_info, attached.away) {
            zlc_plugin_host::Endpoint::close(&link);
            return Err(error);
        }
        let (lost, name) = (host.clone(), instance.to_owned());
        let (noted, again) = (self.0.note.clone(), instance.to_owned());
        link.on_failure(move |reason| noted(&name, &format!("FABRIC BROKE {reason}")), move |reason| lost.lost(&again, reason));
        (self.0.note)(instance, &format!("FABRIC LINKED {} on {} ({}:{port}, bench fabric protocol v{})", published, attached.publisher, address, zlc_fabric::FABRIC_VERSION));
        Ok(point)
    }

    /// Watch `instance`, a client of another computer's own server (`type_id`, announced
    /// there: the pulse board as sequencer.hardware, the SLM head as slm.hamamatsu_x15213):
    /// when a bench computer at its `host` announces that server, the fabric says when that
    /// computer withdraws it or goes away -- the link, beats and words a remote.device's are
    /// lost by -- and `lost` is told why. A server no bench computer announces is not watched.
    /// Either way the device's log says so: watched by whom, or not watched and why.
    pub fn watch(&self, registry: Arc<Registry>, instance: &str, type_id: &str, parameters: &Value, lost: impl Fn(&str) + Send + Sync + 'static) {
        let say = |line: String| (self.0.note)(instance, &line);
        let Some(host) = parameters["host"].as_str().map(str::trim).filter(|host| !host.is_empty()) else {
            return say(format!("FABRIC NOT WATCHED {type_id}: it names no host, so no bench computer's announcement of its server can be followed"));
        };
        let server = format!("{host}:{}", parameters["port"]);
        // Where a fabric listens on that host: a named peer there, else this bench's port.
        let mut ports: Vec<u16> = Vec::new();
        let named = zlc_fabric::named_peers().into_iter().filter_map(|peer| match peer.rsplit_once(':') {
            Some((name, port)) => (name == host).then(|| port.parse().ok()).flatten(),
            None => (peer == host).then_some(zlc_fabric::DEFAULT_PORT),
        });
        for port in named.chain([zlc_fabric::port()]) { if !ports.contains(&port) { ports.push(port); } }
        let mut refused = Vec::new();
        for port in ports {
            match Link::watch(host, port, type_id, &parameters["port"], self.bench(), registry.clone()) {
                Ok((link, watched)) => {
                    say(format!("FABRIC WATCHING {type_id} at {server}: announced by {} as {} (bench fabric {host}:{port}, protocol v{})",
                                watched.publisher, watched.instance, zlc_fabric::FABRIC_VERSION));
                    let (noted, name) = (self.0.note.clone(), instance.to_owned());
                    link.on_failure(move |reason| noted(&name, &format!("FABRIC BROKE {reason}")), lost);
                    if let Some(old) = lock(&self.0.watches).insert(instance.to_owned(), link) { old.close(); }
                    return;
                }
                Err(error) => refused.push(format!("{host}:{port}: {error}")),
            }
        }
        say(format!("FABRIC NOT WATCHED {type_id} at {server}: no bench computer announces it ({}); \
                     that computer going away is noticed only when a request to its server fails", refused.join("; ")));
    }

    /// A line of the fabric's in `instance`'s log.
    pub fn say(&self, instance: &str, line: &str) { (self.0.note)(instance, line); }

    /// The device closed here: nothing to watch for it any more.
    pub fn unwatch(&self, instance: &str) {
        let link = lock(&self.0.watches).remove(instance);
        if let Some(link) = link { link.close(); }
    }

    /// Remote on or off for an open device of this computer.
    pub fn publish(&self, host: &PluginHost, instance: &str, role: &str, published: bool) -> Result<Value, String> {
        if published {
            let open = self.publisher(host)?;
            open.publish(instance, role)?;
            Ok(json!({"port": open.port(), "name": self.bench().name}))
        } else {
            let open = lock(&self.0.publisher).clone().ok_or_else(|| format!("{instance} is not published"))?;
            open.withdraw(instance)?;
            self.stop_if_idle(&open);
            Ok(json!({}))
        }
    }

    /// Announce a device that has a server of its own (the pulse board on this
    /// computer): the other computers' scan offers `type_id` at `parameters`
    /// with this computer's address as `host`.
    pub fn publish_own(&self, host: &PluginHost, instance: &str, role: &str, type_id: &str, label: &str, parameters: Value) -> Result<Value, String> {
        let open = self.publisher(host)?;
        open.publish_own(instance, role, type_id, label, parameters);
        Ok(json!({"port": open.port(), "name": self.bench().name}))
    }

    /// The running publisher; listening starts with the first publication and stops with the last.
    fn publisher(&self, host: &PluginHost) -> Result<Arc<Publisher>, String> {
        let mut publisher = lock(&self.0.publisher);
        if let Some(open) = publisher.as_ref() { return Ok(open.clone()); }
        let started = Arc::new(Publisher::start(host.clone(), self.bench(), &zlc_fabric::bind_address(), zlc_fabric::port())?);
        let note = self.0.note.clone();
        started.on_note(move |instance, line| note(instance, line));
        *publisher = Some(started.clone());
        Ok(started)
    }

    /// Nothing on offer any more: stop listening (other machines find nothing here).
    fn stop_if_idle(&self, open: &Arc<Publisher>) {
        let mut publisher = lock(&self.0.publisher);
        if publisher.as_ref().is_some_and(|current| Arc::ptr_eq(current, open)) && open.offers().is_empty() { *publisher = None; }
    }

    /// Take a device back before it closes (Shutdown withdraws first, as v2's did).
    pub fn withdraw_if_published(&self, instance: &str) {
        let open = lock(&self.0.publisher).clone();
        if let Some(open) = open.filter(|open| open.is_published(instance)) {
            let _ = open.withdraw(instance);
            self.stop_if_idle(&open);
        }
    }

    /// It has closed: also one that could not be taken back is on offer no more.
    pub fn closed(&self, instance: &str) {
        let open = lock(&self.0.publisher).clone();
        if let Some(open) = open.filter(|open| open.is_published(instance)) {
            open.closed(instance);
            self.stop_if_idle(&open);
        }
    }

    /// Scan hardware's bench part: `{found, notes}` as the workbench reads a scan.
    pub fn discover(&self, host: &PluginHost) -> Value {
        let (found, notes) = zlc_fabric::discover(&self.bench(), zlc_fabric::port(), &zlc_fabric::named_peers(), host.registry(), Duration::from_secs(1));
        json!({"found": found, "notes": notes})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A watch that cannot be made is said in the device's log, with why: no host, or no bench
    /// computer there announcing the server.
    #[test]
    fn a_watch_says_its_outcome_in_the_device_log() {
        let (said, heard) = std::sync::mpsc::channel();
        let said = Mutex::new(said);
        let bench = Bench::new(Arc::new(move |instance: &str, line: &str| { let _ = said.lock().unwrap().send((instance.to_owned(), line.to_owned())); }));
        let registry = Registry::standalone("watch-outcome");
        bench.watch(registry.clone(), "slm", "slm.hamamatsu_x15213", &json!({"port": 5}), |_| {});
        bench.watch(registry, "board", "sequencer.hardware", &json!({"host": "127.0.0.1", "port": 18861}), |_| {});
        let lines: Vec<(String, String)> = heard.try_iter().collect();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].0 == "slm" && lines[0].1.starts_with("FABRIC NOT WATCHED slm.hamamatsu_x15213: it names no host"), "{lines:?}");
        assert!(lines[1].0 == "board" && lines[1].1.starts_with("FABRIC NOT WATCHED sequencer.hardware at 127.0.0.1:18861: no bench computer announces it (127.0.0.1:"),
                "{lines:?}");
        assert!(lock(&bench.0.watches).is_empty());
    }
}
