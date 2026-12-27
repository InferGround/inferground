//! What becomes of the stop token that ends a request, from the rank workers' wire to the seam. The workers
//! are shell scripts that answer each prompt (one token, the case's number) with fixed lines. The shared
//! layer counts the token (`counts_stop_token`) from the end's `Finish::Stop`; what it needs from here is
//! the token's logprob, and that the token is in neither the events' ids nor the end's usage.

use super::*;
use inferground_backend::EventStream;
use mimo26f_engine::serve_front::{ConstraintRow, ConstraintSource, Constraints, Routing, Spec, WorkerSpec, MASK_WORDS, RANKS};
use std::sync::Mutex;

/// An EOS id, and an id of `stop_token_ids`.
const EOS: u32 = 7;
const STOP_ID: u32 = 9;

/// Rank 0; `$k` is the key of the request the line is about.
const RANK0: &str = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'
n=0
admit() { printf '{"event":"admitted","keys":[%s]%s}\n' "$k" "$1"; }
step() { n=$((n+1)); printf '{"event":"step","epoch":%s,"items":[%s]%s}\n' "$n" "$1" "$2"; }
retire() { printf '{"event":"retired","keys":[%s]}\n' "$k"; }
while IFS= read -r line; do
  k=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"input_ids":[11]'*) admit ",\"cached\":[[$k,128]]"
      step "[$k,7,true,\"stop\",[-0.25,[[7,-0.25],[5,-1.5],[6,-3.0]]]]"; retire;;
    *'"input_ids":[12]'*) admit; step "[$k,5,false]"; step "[$k,6,false]"; step "[$k,9,true,\"stop\"]"; retire;;
    *'"input_ids":[13]'*) admit; step "[$k,7,false]"; step "[$k,5,true]"; retire;;
    *'"input_ids":[14]'*) admit; step "[$k,5,false,[-0.5,[]]]"; step "[$k,6,true,[-0.75,[]]]"; retire;;
    *'"input_ids":[15]'*) admit; step "[$k,5,false]" ",\"drafts_of\":[[$k,[]]]";;
    *'"op":"mask"'*) step "[$k,7,true,\"stop\"]"; retire;;
    *'"input_ids":[16]'*) admit; step "[$k,5,false]";;
    *'"op":"cancel"'*) step "[$k,7,true,\"stop\",[-0.25,[]]]"; retire;;
    *'"input_ids":[17]'*) admit; step "[$k,5,false,[-0.5,[[5,-0.5]]]]"; step "[$k,9,true,\"stop\",[-0.25,[[9,-0.25]]]]"; retire;;
  esac
done"#;
const OTHERS: &str = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;

/// A matcher that allows every token; the tokens it was given, per step.
#[derive(Clone)]
struct Allows(Arc<Mutex<Vec<Vec<u32>>>>);
impl ConstraintSource for Allows {
    fn rank(&self) -> Box<dyn Constraints> {
        Box::new(self.clone())
    }
    fn first_mask(&self, _: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String> {
        bitmap.fill(u32::MAX);
        Ok(())
    }
}
impl Constraints for Allows {
    fn admit(&mut self, _: u64, _: Box<dyn std::any::Any + Send>) -> Result<(), String> {
        Ok(())
    }
    fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
        assert_eq!(bitmap.len(), rows.len() * MASK_WORDS);
        bitmap.fill(u32::MAX);
        self.0.lock().unwrap().extend(rows.iter().map(|r| r.accept.to_vec()));
        Ok(vec![true; rows.len()])
    }
    fn release(&mut self, _: u64) {}
}

/// A token's logprob: the token, its value, the alternatives.
type Lp = (u32, f32, Vec<(u32, f32)>);

/// What the shared layer reads of one request.
#[derive(Debug, Default, PartialEq)]
struct Seen {
    ids: Vec<u32>,
    logprobs: Vec<Lp>,
    /// The first event's `cached_tokens`, if it was not the end.
    cached: Option<u32>,
    finish: Option<Finish>,
    /// The end's prompt, completion and cached tokens.
    usage: (u32, u32, u32),
    /// The stop token's logprob, read after the end.
    stop: Option<Lp>,
}

fn read(stream: &EventStream) -> Seen {
    let lp = |v: &TokenLogprob| (v.token, v.logprob, v.top.iter().copied().collect::<Vec<_>>());
    let mut s = Seen::default();
    while let Some(event) = stream.recv_blocking() {
        assert!(s.finish.is_none(), "an event after the end: {event:?}");
        match event {
            Event::Tokens { ids, logprobs, cached_tokens } => {
                s.cached = s.cached.or(cached_tokens);
                s.ids.extend(ids);
                s.logprobs.extend(logprobs.iter().flatten().map(lp));
            }
            Event::End { finish, usage } => {
                s.finish = Some(finish);
                s.usage = (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens);
                s.stop = stream.take_stop_logprob().as_ref().map(lp);
            }
        }
    }
    s
}

#[test]
fn the_stop_token_s_logprob_reaches_the_seam_and_nothing_else_of_it() {
    let dir = std::env::temp_dir().join(format!("mimo26f-stop-token-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let workers = (0..RANKS)
        .map(|rank| WorkerSpec {
            command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { RANK0 } else { OTHERS }.into()],
            env: vec![("PATH".into(), "/usr/bin:/bin".into()), ("RANK".into(), rank.to_string())],
            cwd: dir.clone(),
        })
        .collect();
    let spec = Spec {
        workers,
        sync: dir.join("sync"),
        control: dir.join("control"),
        port: 0,
        active_per_rank: 16,
        resident_tokens: 9216,
        queue_capacity: 16,
        request_timeout: Duration::from_secs(60),
        ready_timeout: Duration::from_secs(30),
        hold_submissions: Vec::new(),
        hold_by_rid: false,
        dp_routing: Routing::RoundRobin,
        nccl_library: None,
        eos_token_ids: None,
    };
    let (front, _, _) = Front::launch(spec).unwrap();
    let accepted = Arc::new(Mutex::new(Vec::new()));
    front.set_constraints(Box::new(Allows(accepted.clone())));
    // `stops` is what the shared layer makes of a request: the EOS ids unless `ignore_eos`, and its
    // `stop_token_ids`. `top`: the alternatives asked for, none without logprobs.
    let submit = |case: u32, stops: &[u32], max_new_tokens: u32, top: usize, constrained: bool| {
        let (sink, stream) = inferground_backend::event_channel(0);
        let publisher = Box::new(Publisher { sink, first: true, cached: 0, top });
        let submission = Submission {
            rid: None,
            input_ids: vec![case],
            max_new_tokens,
            min_new_tokens: 0,
            stop_token_ids: stops.to_vec(),
            routed_rank: Some(0),
            sampling: None,
            extras: None,
            cache_salt: None,
        };
        let key = if constrained {
            front.submit_constrained(submission, Box::new(()), publisher)
        } else {
            front.submit(submission, publisher)
        };
        (key.unwrap(), stream)
    };
    let run = |case, stops: &[u32], max_new, top| read(&submit(case, stops, max_new, top, false).1);
    let both = [EOS, STOP_ID];

    // The first token is an EOS: no output; its logprob, cut to the two alternatives asked for; the prompt
    // tokens the cache served, in the end.
    assert_eq!(
        run(11, &both, 8, 2),
        Seen {
            finish: Some(Finish::Stop(EOS)),
            usage: (1, 0, 128),
            stop: Some((EOS, -0.25, vec![(7, -0.25), (5, -1.5)])),
            ..Seen::default()
        }
    );
    // An id of `stop_token_ids` after two tokens, logprobs not asked for.
    assert_eq!(
        run(12, &both, 8, 0),
        Seen { ids: vec![5, 6], cached: Some(0), finish: Some(Finish::Stop(STOP_ID)), usage: (1, 2, 0), ..Seen::default() }
    );
    // The same with logprobs but no alternatives (`logprobs: 0`).
    let s = run(17, &both, 8, 0);
    assert_eq!((s.logprobs, s.stop), (vec![(5, -0.5, vec![])], Some((STOP_ID, -0.25, vec![]))));
    // `ignore_eos`: the EOS is an output token as any other.
    assert_eq!(
        run(13, &[], 2, 0),
        Seen { ids: vec![7, 5], cached: Some(0), finish: Some(Finish::Length), usage: (1, 2, 0), ..Seen::default() }
    );
    // `max_new_tokens` reached: no stop token.
    let s = run(14, &both, 2, 0);
    assert_eq!((s.ids, s.logprobs.len(), s.stop, s.finish, s.usage), (vec![5, 6], 2, None, Some(Finish::Length), (1, 2, 0)));
    // A constrained request that ends at an EOS: its matcher takes the output alone.
    let s = read(&submit(15, &both, 8, 0, true).1);
    assert_eq!((s.ids, s.stop, s.finish, s.usage), (vec![5], None, Some(Finish::Stop(EOS)), (1, 1, 0)));
    assert_eq!(*accepted.lock().unwrap(), vec![vec![5]]);
    // Cancelled, by an abort or for a stop string the shared layer found, with a stop token of the rank on
    // its way: that token is dropped.
    let (key, stream) = submit(16, &both, 8, 0, false);
    let Some(Event::Tokens { ids, .. }) = stream.recv_blocking() else { panic!("no tokens") };
    assert_eq!(ids.as_slice(), &[5]);
    front.cancel_request(key);
    assert_eq!(read(&stream), Seen { finish: Some(Finish::Abort), usage: (1, 1, 0), ..Seen::default() });

    assert!(front.healthy(), "{:?}", front.failure());
    front.stop(Duration::from_millis(500));
    std::fs::remove_dir_all(&dir).unwrap();
}
