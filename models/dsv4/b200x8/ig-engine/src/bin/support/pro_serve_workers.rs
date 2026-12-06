//! Eight native Pro workers and the slot planner, driven over their existing NDJSON
//! protocols (R2 A1). Semantics follow scripts/dsv4/pro-runtime-client.py
//! (`NativeProRuntime.exchange` / `_receive`) and pro-continuous-slots.py
//! (`NativeSlotPlanner`); nothing in the worker or planner protocol changes.
use super::slot_planner::{Command as SlotCommand, SlotPlanner};
use super::wire::{canonical_digest, discard, monotonic_ns, object, OWNERS, R};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

/// Worker pipe capacity (the unprivileged Linux maximum by default).
const PIPE_BYTES: libc::c_int = 1 << 20;

#[derive(Clone, Debug)]
pub struct ProcessSpec {
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub stderr: String,
}

impl ProcessSpec {
    pub fn parse(value: &Value) -> R<Self> {
        let argv = value["argv"]
            .as_array()
            .ok_or("process argv absent")?
            .iter()
            .map(|item| item.as_str().map(str::to_string).ok_or("process argv must be strings"))
            .collect::<Result<Vec<_>, _>>()?;
        let env = value["env"]
            .as_object()
            .ok_or("process env absent")?
            .iter()
            .map(|(key, item)| {
                item.as_str()
                    .map(|text| (key.clone(), text.to_string()))
                    .ok_or("process env values must be strings")
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let stderr = value["stderr"].as_str().ok_or("process stderr path absent")?.to_string();
        if argv.is_empty() {
            return Err("process argv is empty".into());
        }
        Ok(Self { argv, env, stderr })
    }

    fn command(&self) -> R<Command> {
        let mut command = Command::new(&self.argv[0]);
        command.args(&self.argv[1..]).env_clear().envs(&self.env);
        let log = File::create(&self.stderr).map_err(|e| format!("{}: {e}", self.stderr))?;
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::from(log));
        Ok(command)
    }
}

pub struct WorkerGroup {
    /// R2 D-3e: per-op broadcast cost (ns) `[serialize, write, wait, count,
    /// emit skew, transport, queue, turnaround]`: replies stamped `emit_ns` by
    /// the worker and `_recv_ns` by the reader give the spread of the eight
    /// emissions, the slowest emit-to-reader delay and the reader-to-main
    /// delay; turnaround runs from the previous broadcast's last reply to this
    /// packet's last write.
    pub io: BTreeMap<String, [u64; 8]>,
    last_done: Option<u128>,
    /// R2 D-3e: run once the next broadcast's packets are written (the
    /// deferred token publication), so it overlaps the workers' step.
    pub after_write: Option<Box<dyn FnOnce() + Send>>,
    children: Vec<Child>,
    stdins: Vec<ChildStdin>,
    events: Receiver<(usize, Value)>,
    counter: u64,
    /// R2 E-19: ids written by `send` and not yet received, and replies of a
    /// later one of them that arrived while an earlier one was received.
    outstanding: BTreeSet<u64>,
    early: Vec<(usize, Value)>,
    closed: bool,
    /// Optional command digest log: one `{"op","owner","sha"}` row per packet, where `sha`
    /// is the canonical digest of the packet without `id`/`op` (the A1 replay gate).
    pub log: Option<BufWriter<File>>,
    /// Exit codes observed by `quit`, in rank order.
    pub exits: Vec<Option<i32>>,
}

impl WorkerGroup {
    fn log_packet(&mut self, operation: &str, owners: &[usize], fields: &Map<String, Value>) {
        if let Some(out) = self.log.as_mut() {
            let sha = canonical_digest(&Value::Object(fields.clone()));
            for owner in owners {
                let _ = writeln!(out, "{}", json!({"op": operation, "owner": owner, "sha": sha}));
            }
        }
    }

    pub fn spawn(specs: &[ProcessSpec]) -> R<Self> {
        if specs.len() != OWNERS {
            return Err("native Pro needs eight worker specs".into());
        }
        let mut children = Vec::with_capacity(OWNERS);
        for (rank, spec) in specs.iter().enumerate() {
            children.push(spec.command()?.spawn().map_err(|e| format!("rank {rank} spawn: {e}"))?);
        }
        Self::from_children(children)
    }

    /// Adopt eight already spawned workers, in rank order, whose
    /// stdin and stdout are pipes (the `inferground worker` processes of `dsv4pro-serve`).
    pub fn from_children(children: Vec<Child>) -> R<Self> {
        if children.len() != OWNERS {
            return Err("native Pro needs eight workers".into());
        }
        let (sender, events) = channel();
        let mut stdins = Vec::with_capacity(OWNERS);
        let mut adopted = Vec::with_capacity(OWNERS);
        for (rank, mut child) in children.into_iter().enumerate() {
            let stdin = child.stdin.take().ok_or("worker stdin absent")?;
            let stdout = child.stdout.take().ok_or("worker stdout absent")?;
            let spin = super::spin_lines::enabled("R2_PRO_SPIN_WAIT");
            // R2 D-3e: a fused graph step packet (~90 KB) exceeds the default 64 KB
            // pipe, which would make each rank's write wait for that rank's read.
            for fd in [std::os::fd::AsRawFd::as_raw_fd(&stdin), std::os::fd::AsRawFd::as_raw_fd(&stdout)] {
                // SAFETY: F_SETPIPE_SZ on a pipe fd this process owns; failure keeps the default size.
                unsafe { libc::fcntl(fd, libc::F_SETPIPE_SZ, PIPE_BYTES) };
            }
            stdins.push(stdin);
            // R2 D-3e (`R2_PRO_SPIN_WAIT=1`): the readers spin on their pipes too.
            let lines: Box<dyn Iterator<Item = std::io::Result<String>> + Send> = if spin {
                Box::new(super::spin_lines::SpinLines::new(stdout).map_err(|e| format!("rank {rank} stdout: {e}"))?)
            } else {
                Box::new(BufReader::new(stdout).lines())
            };
            let sender = sender.clone();
            thread::Builder::new()
                .name(format!("pro-worker-reader-{rank}"))
                .spawn(move || {
                    for line in lines {
                        let Ok(line) = line else { break };
                        if let Ok(mut value) = serde_json::from_str::<Value>(&line) {
                            if value.get("emit_ns").is_some() {
                                value["_recv_ns"] = json!(monotonic_ns() as u64);
                            }
                            if sender.send((rank, value)).is_err() {
                                return;
                            }
                        }
                    }
                    let _ = sender.send((rank, json!({"type": "eof"})));
                })
                .map_err(|e| format!("reader thread: {e}"))?;
            adopted.push(child);
        }
        Ok(Self { io: BTreeMap::new(), last_done: None, after_write: None, children: adopted, stdins, events, counter: 0, outstanding: BTreeSet::new(), early: Vec::new(), closed: false, log: None, exits: Vec::new() })
    }

    pub fn pids(&self) -> Vec<u32> {
        self.children.iter().map(Child::id).collect()
    }

    fn failed(&mut self) -> Vec<(usize, i32)> {
        let mut failed = Vec::new();
        for (rank, child) in self.children.iter_mut().enumerate() {
            if let Ok(Some(status)) = child.try_wait() {
                if !status.success() {
                    failed.push((rank, status.code().unwrap_or(-1)));
                }
            }
        }
        failed
    }

    /// `NativeProRuntime._receive`: one reply of `kind` from every owner, in owner order.
    pub fn receive(
        &mut self,
        kind: &str,
        identifier: Option<u64>,
        timeout: Duration,
        owners: &[usize],
    ) -> R<Vec<Value>> {
        let deadline = Instant::now() + timeout;
        let mut out: BTreeMap<usize, Value> = BTreeMap::new();
        let mut early = Vec::new();
        if let Some(id) = identifier {
            if self.outstanding.remove(&id) {
                (early, self.early) = std::mem::take(&mut self.early).into_iter()
                    .partition(|(_, value)| value["id"].as_u64() == Some(id));
            }
        }
        let mut early = early.into_iter();
        while out.len() < owners.len() {
            if let Some((rank, value)) = early.next() {
                Self::accept(&mut out, kind, identifier, owners, rank, value)?;
                continue;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "native Pro {kind} timed out; ranks received {:?}",
                    out.keys().collect::<Vec<_>>()
                ));
            }
            let wait = (deadline - now).min(Duration::from_secs(1));
            let received = if super::spin_lines::enabled("R2_PRO_SPIN_WAIT") {
                // R2 D-3e: spin, so the scheduling core keeps its frequency.
                let until = now + wait;
                loop {
                    match self.events.try_recv() {
                        Ok(item) => break Ok(item),
                        Err(TryRecvError::Disconnected) => break Err(RecvTimeoutError::Disconnected),
                        Err(TryRecvError::Empty) if Instant::now() >= until => break Err(RecvTimeoutError::Timeout),
                        Err(TryRecvError::Empty) => std::hint::spin_loop(),
                    }
                }
            } else {
                self.events.recv_timeout(wait)
            };
            let (rank, value) = match received {
                Ok(item) => item,
                Err(RecvTimeoutError::Timeout) => {
                    let failed = self.failed();
                    if !failed.is_empty() {
                        return Err(format!("native Pro worker failed: {failed:?}"));
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return Err("native Pro readers stopped".into()),
            };
            if value["type"] == "eof" {
                if kind == "quit" && out.contains_key(&rank) {
                    continue;
                }
                return Err(format!("native Pro rank {rank} exited: {value}"));
            }
            // R2 E-19: a reply to a later packet written by `send` waits there.
            if let Some(later) = value["id"].as_u64().filter(|later| identifier != Some(*later) && self.outstanding.contains(later)) {
                if identifier.is_some_and(|id| later < id) {
                    return Err(format!("native Pro reply to an older packet arrived late: {value}"));
                }
                self.early.push((rank, value));
                continue;
            }
            Self::accept(&mut out, kind, identifier, owners, rank, value)?;
        }
        Ok(owners.iter().map(|owner| out.remove(owner).expect("owner reply present")).collect())
    }

    fn accept(out: &mut BTreeMap<usize, Value>, kind: &str, identifier: Option<u64>, owners: &[usize],
              rank: usize, value: Value) -> R<()> {
        let id_ok = identifier.is_none_or(|id| value["id"].as_u64() == Some(id));
        if value["type"].as_str() != Some(kind)
            || !id_ok
            || value["rank"].as_u64() != Some(rank as u64)
            || out.contains_key(&rank)
            || !owners.contains(&rank)
        {
            return Err(format!("native Pro response sequence or owner differs: {value}"));
        }
        out.insert(rank, value);
        Ok(())
    }

    /// R2 E-19: write the same packet to all eight owners without waiting
    /// for their replies; `receive(response, Some(id), ..)` collects them.
    /// Each owner answers its packets in the order they were written.
    pub fn send(&mut self, operation: &str, fields: Map<String, Value>) -> R<u64> {
        if self.closed {
            return Err("native Pro runtime is closed".into());
        }
        self.counter += 1;
        self.log_packet(operation, &(0..OWNERS).collect::<Vec<_>>(), &fields);
        let mut packet = object(vec![("id", json!(self.counter)), ("op", json!(operation))]);
        packet.extend(fields);
        let packet = Value::Object(packet);
        let mut line = serde_json::to_vec(&packet).map_err(|e| e.to_string())?;
        line.push(b'\n');
        for (owner, stream) in self.stdins.iter_mut().enumerate() {
            stream
                .write_all(&line)
                .and_then(|()| stream.flush())
                .map_err(|e| format!("rank {owner} stdin: {e}"))?;
        }
        if let Some(after) = self.after_write.take() {
            after();
        }
        discard(packet);
        self.outstanding.insert(self.counter);
        Ok(self.counter)
    }

    /// `NativeProRuntime.exchange`: one global id per exchange, packets to the listed owners.
    pub fn exchange(
        &mut self,
        operation: &str,
        response: &str,
        fields_by_owner: &[(usize, Map<String, Value>)],
        timeout: Duration,
    ) -> R<Vec<Value>> {
        if self.closed {
            return Err("native Pro runtime is closed".into());
        }
        self.counter += 1;
        for (owner, fields) in fields_by_owner {
            self.log_packet(operation, &[*owner], fields);
            let mut packet = object(vec![("id", json!(self.counter)), ("op", json!(operation))]);
            for (key, value) in fields {
                packet.insert(key.clone(), value.clone());
            }
            let mut line = serde_json::to_vec(&Value::Object(packet)).map_err(|e| e.to_string())?;
            line.push(b'\n');
            let stream = &mut self.stdins[*owner];
            stream
                .write_all(&line)
                .and_then(|()| stream.flush())
                .map_err(|e| format!("rank {owner} stdin: {e}"))?;
        }
        let owners: Vec<usize> = fields_by_owner.iter().map(|(owner, _)| *owner).collect();
        self.receive(response, Some(self.counter), timeout, &owners)
    }

    /// The same fields to all eight owners; serialized once.
    pub fn broadcast(
        &mut self,
        operation: &str,
        response: &str,
        fields: Map<String, Value>,
        timeout: Duration,
    ) -> R<Vec<Value>> {
        if self.closed {
            return Err("native Pro runtime is closed".into());
        }
        self.counter += 1;
        self.log_packet(operation, &(0..OWNERS).collect::<Vec<_>>(), &fields);
        let started = Instant::now();
        let mut packet = object(vec![("id", json!(self.counter)), ("op", json!(operation))]);
        packet.extend(fields);
        let packet = Value::Object(packet);
        let mut line = serde_json::to_vec(&packet).map_err(|e| e.to_string())?;
        line.push(b'\n');
        let serialized = Instant::now();
        for (owner, stream) in self.stdins.iter_mut().enumerate() {
            stream
                .write_all(&line)
                .and_then(|()| stream.flush())
                .map_err(|e| format!("rank {owner} stdin: {e}"))?;
        }
        let written = Instant::now();
        let written_ns = monotonic_ns();
        if let Some(after) = self.after_write.take() {
            after();
        }
        discard(packet);
        let owners: Vec<usize> = (0..OWNERS).collect();
        let replies = self.receive(response, Some(self.counter), timeout, &owners)?;
        let done = monotonic_ns();
        let row = self.io.entry(operation.to_string()).or_default();
        for (sum, value) in row.iter_mut().zip([serialized - started, written - serialized, written.elapsed()]) {
            *sum += value.as_nanos() as u64;
        }
        row[3] += 1;
        let stamps: Vec<(u64, u64)> = replies.iter()
            .filter_map(|reply| Some((reply["emit_ns"].as_u64()?, reply["_recv_ns"].as_u64()?))).collect();
        if stamps.len() == OWNERS {
            let first = stamps.iter().map(|s| s.0).min().unwrap_or(0);
            let last = stamps.iter().map(|s| s.0).max().unwrap_or(0);
            row[4] += last - first;
            row[5] += stamps.iter().map(|s| s.1.saturating_sub(s.0)).max().unwrap_or(0);
            row[6] += (done as u64).saturating_sub(stamps.iter().map(|s| s.1).max().unwrap_or(0));
        }
        if let Some(previous) = self.last_done {
            row[7] += (written_ns - previous) as u64;
        }
        self.last_done = Some(done);
        Ok(replies)
    }

    /// Collective `quit` (all eight must exit 0), as `NativeProRuntime.close` without force.
    pub fn quit(&mut self, timeout: Duration) -> R<Vec<Value>> {
        let replies = self.broadcast("quit", "quit", Map::new(), timeout)?;
        self.closed = true;
        if let Some(out) = self.log.as_mut() {
            let _ = out.flush();
        }
        self.exits.clear();
        for (rank, child) in self.children.iter_mut().enumerate() {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match child.try_wait() {
                    Ok(Some(status)) if status.success() => {
                        self.exits.push(status.code());
                        break;
                    }
                    Ok(Some(status)) => return Err(format!("rank {rank} quit exit {status}")),
                    Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(format!("rank {rank} did not exit after quit"));
                    }
                }
            }
        }
        Ok(replies)
    }

    /// End the workers after a failure (the orderly path is the `quit`
    /// exchange): SIGKILL at once. Workers ignore SIGTERM and SIGINT
    /// (`inferground_backend::worker_init`: the frontend owns shutdown), so a
    /// SIGTERM here would only wait out a grace period.
    pub fn terminate(&mut self) {
        self.closed = true;
        for child in &mut self.children {
            if let Ok(None) = child.try_wait() {
                let _ = child.kill();
            }
        }
        for child in &mut self.children {
            let _ = child.wait();
        }
    }
}

/// `NativeSlotPlanner`: strict 1:1 NDJSON exchange, `{"op":..}` in, `{"type":op,..}` out.
pub struct Planner {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Planner {
    pub fn spawn(spec: &ProcessSpec, epoch: u64) -> R<Self> {
        let mut child = spec.command()?.spawn().map_err(|e| format!("planner spawn: {e}"))?;
        let stdin = child.stdin.take().ok_or("planner stdin absent")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("planner stdout absent")?);
        let mut planner = Self { child, stdin, stdout };
        let ready = planner.receive("planner_ready")?;
        if ready["epoch"].as_u64() != Some(epoch) {
            planner.close();
            return Err("Native planner epoch differs".into());
        }
        Ok(planner)
    }

    fn receive(&mut self, kind: &str) -> R<Value> {
        let mut line = String::new();
        let read = self.stdout.read_line(&mut line).map_err(|e| format!("planner read: {e}"))?;
        if read == 0 {
            return Err("Native planner stopped; see planner.stderr.log".into());
        }
        let reply: Value = serde_json::from_str(&line).map_err(|e| format!("planner reply: {e}"))?;
        if reply["type"].as_str() != Some(kind) {
            return Err(format!("Native planner response differs: {reply}"));
        }
        Ok(reply)
    }

    pub fn exchange(&mut self, operation: &str, fields: Map<String, Value>) -> R<Value> {
        let mut packet = object(vec![("op", json!(operation))]);
        packet.extend(fields);
        let mut line = serde_json::to_vec(&Value::Object(packet)).map_err(|e| e.to_string())?;
        line.push(b'\n');
        self.stdin
            .write_all(&line)
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("planner stdin: {e}"))?;
        self.receive(operation)
    }

    pub fn close(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            // SAFETY: plain SIGTERM to our own child pid, as Python's terminate().
            unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while matches!(self.child.try_wait(), Ok(None)) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

/// R2 D-3e: the slot planner, either the `--plan-slots` process or the same
/// scheduler core inside ig-pro-serve (`R2_PRO_PLANNER_IN_PROCESS=1` in the
/// planner's environment), which skips the pipe and the text JSON round trip.
/// The in-process planner takes its arguments from the process spec.
pub enum PlannerLink {
    Process(Planner),
    Local(Box<SlotPlanner>),
}

impl PlannerLink {
    pub fn start(spec: &ProcessSpec, epoch: u64) -> R<Self> {
        let flag = |key: &str| spec.env.get(key).map(String::as_str) == Some("1");
        if !flag("R2_PRO_PLANNER_IN_PROCESS") {
            return Planner::spawn(spec, epoch).map(Self::Process);
        }
        let value = |name: &str| -> R<usize> {
            let at = spec.argv.iter().position(|item| item == name).ok_or(format!("planner {name} absent"))?;
            spec.argv.get(at + 1).and_then(|item| item.parse().ok()).ok_or(format!("planner {name} value"))
        };
        if spec.argv.get(1).map(String::as_str) != Some("--plan-slots") || value("--epoch")? as u64 != epoch {
            return Err("In-process planner arguments differ from the planner spec".into());
        }
        let variable = spec.argv.iter().any(|item| item == "--variable-full-prefill");
        let planner = SlotPlanner::new(epoch, value("--max-context")?, value("--prefill-rows")?, variable,
                                       flag("IG_PRO_NEXTN_MTP"))?;
        Ok(Self::Local(Box::new(planner)))
    }

    pub fn in_process(&self) -> bool {
        matches!(self, Self::Local(_))
    }

    pub fn exchange(&mut self, operation: &str, fields: Map<String, Value>) -> R<Value> {
        match self {
            Self::Process(planner) => planner.exchange(operation, fields),
            Self::Local(planner) => {
                let mut packet = object(vec![("op", json!(operation))]);
                packet.extend(fields);
                let command: SlotCommand =
                    serde_json::from_value(Value::Object(packet)).map_err(|e| format!("planner command: {e}"))?;
                let reply = planner.handle(command)?.ok_or("in-process planner has no reply to quit")?;
                if reply["type"].as_str() != Some(operation) {
                    return Err(format!("Native planner response differs: {reply}"));
                }
                Ok(reply)
            }
        }
    }

    /// `complete`; the in-process planner reads the completions in place.
    pub fn complete(&mut self, step: &Value, completions: &Value) -> R<Value> {
        match self {
            Self::Process(planner) => planner.exchange("complete",
                object(vec![("step", step.clone()), ("completions", completions.clone())])),
            Self::Local(planner) => {
                use serde::Deserialize;
                let command = SlotCommand::Complete {
                    step: Deserialize::deserialize(step).map_err(|e| format!("planner step: {e}"))?,
                    completions: Deserialize::deserialize(completions).map_err(|e| format!("planner completions: {e}"))?,
                };
                planner.handle(command)?.ok_or_else(|| "in-process planner has no completion reply".into())
            }
        }
    }

    pub fn close(&mut self) {
        if let Self::Process(planner) = self {
            planner.close();
        }
    }
}
