//! What the front end sends is what the worker reads: every submission the front end takes, with
//! each field at its bound, goes through the worker's own frame parser, and every one the parser
//! would refuse (which ends the worker, and the service) is refused before a frame is written.
use super::*;
use crate::serve_front::{
    ConstraintRow, Constraints, EventSink, Finish, FlushTier, Front, Refusal, Spec, Submission, WorkerSpec, RANKS,
};
use crate::serve_scheduler::TokenLogprob;
use crate::serve_wire::{Sample, VOCAB as WIRE_VOCAB};
use serde_json::Value;
use std::time::Duration;

fn parse(v: &Value) -> std::result::Result<Inbound, String> {
    parse_inbound(v).map_err(|e| e.to_string())
}
fn reads(v: &Value) -> bool {
    parse(v).is_ok()
}

struct Quiet;
impl EventSink for Quiet {
    fn tokens(&mut self, _: &[u32], _: Option<&[TokenLogprob]>) {}
    fn end(&mut self, _: Finish, _: u32, _: u32) {}
}

/// A grammar that allows every token.
struct AllowsAll;
impl Constraints for AllowsAll {
    fn admit(&mut self, _: u64, _: Box<dyn std::any::Any + Send>) -> std::result::Result<(), String> {
        Ok(())
    }
    fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> std::result::Result<Vec<bool>, String> {
        bitmap.fill(u32::MAX);
        Ok(vec![true; rows.len()])
    }
    fn release(&mut self, _: u64) {}
}

/// Rank 0 answers its first submission with a step that asks for the masks of three drafts.
const ASKS_FOR_MASKS: &str = r#"printf '{"event":"ready","rank":0,"reservation_extra":0}\n'; n=0
while IFS= read -r line; do printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*) n=$((n+1))
    if [ "$n" = 1 ]; then k=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
      printf '{"event":"admitted","keys":[%s]}\n' "$k"
      printf '{"event":"step","epoch":1,"items":[[%s,5,false]],"drafts_of":[[%s,[5,6,7]]]}\n' "$k" "$k"
    fi;;
    *'"op":"stop"'*) exit 0;;
  esac
done"#;
/// Rank 0 refuses its first two submissions and leaves the later ones waiting.
const REFUSES: &str = r#"printf '{"event":"ready","rank":0,"reservation_extra":0}\n'; n=0
while IFS= read -r line; do printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*) n=$((n+1))
    if [ "$n" -le 2 ]; then k=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
      printf '{"event":"refused","keys":[%s],"reason":"stop token outside the vocabulary"}\n' "$k"
    fi;;
    *'"op":"stop"'*) exit 0;;
  esac
done"#;

/// A front end over stand-in ranks that log what they are sent and end at the stop frame.
fn front(name: &str) -> (std::path::PathBuf, std::sync::Arc<Front>) {
    front_with(name, ASKS_FOR_MASKS)
}
fn front_with(name: &str, rank0: &str) -> (std::path::PathBuf, std::sync::Arc<Front>) {
    let dir = std::env::temp_dir().join(format!("glm53f-request-bounds-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"; sed '/"op":"stop"/q' > "$LOG""#;
    let workers = (0..RANKS)
        .map(|rank| WorkerSpec {
            command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
            env: vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                ("RANK".into(), rank.to_string()),
                ("LOG".into(), dir.join(format!("input-{rank}")).display().to_string()),
            ],
            cwd: dir.clone(),
        })
        .collect();
    let spec = Spec {
        workers,
        sync: dir.join("sync"),
        control: dir.join("control"),
        port: 0,
        active_per_rank: 8,
        resident_tokens: 1 << 20,
        queue_capacity: 64,
        request_timeout: Duration::from_secs(600),
        ready_timeout: Duration::from_secs(60),
        hold_submissions: 0,
        nccl_library: None,
        eos_token_ids: None,
    };
    let (front, _, _) = Front::launch(spec).unwrap();
    front.set_constraints(Box::new(AllowsAll));
    (dir, front)
}

fn sent(dir: &std::path::Path) -> Vec<String> {
    (0..RANKS)
        .flat_map(|rank| {
            let text = std::fs::read_to_string(dir.join(format!("input-{rank}"))).unwrap_or_default();
            text.lines().map(str::to_owned).collect::<Vec<_>>()
        })
        .collect()
}

fn plain() -> Submission {
    Submission { input_ids: vec![1; 8], max_new_tokens: 4, routed_rank: Some(7), ..Default::default() }
}
fn sampled(sample: Sample) -> Submission {
    Submission { sampling: Some(sample), ..plain() }
}
const HOT: Sample = Sample { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, seed: None };
fn extras(x: SamplingExtras) -> Submission {
    Submission { extras: Some(x), ..plain() }
}
fn bias(entries: Vec<(u32, f32)>) -> Submission {
    extras(SamplingExtras { logit_bias: entries, ..Default::default() })
}

const SALT: usize = MAX_CACHE_SALT_BYTES;
const TOP: u32 = WIRE_VOCAB - 1;
const TINY: f32 = f32::from_bits(1);

/// Every field at its bounds.
fn taken() -> Vec<(&'static str, Submission)> {
    let penalties = |f: f32, p: f32, r: f32| {
        extras(SamplingExtras { frequency_penalty: f, presence_penalty: p, repetition_penalty: r, ..Default::default() })
    };
    vec![
        ("plain", plain()),
        ("the last token ids", Submission { input_ids: vec![0, TOP], stop_token_ids: vec![TOP, 0, TOP], ..plain() }),
        ("min_new_tokens = max_new_tokens", Submission { stop_token_ids: vec![TOP], min_new_tokens: 4, ..plain() }),
        ("min_new_tokens without stop ids", Submission { min_new_tokens: 4, ..plain() }),
        ("the longest output", Submission { max_new_tokens: (1 << 20) - 128, ..plain() }),
        ("sampled", sampled(HOT)),
        ("the smallest sampling values", sampled(Sample { temperature: TINY, top_p: TINY, top_k: 1, min_p: 0.0, seed: Some(0) })),
        (
            "the largest sampling values",
            sampled(Sample { temperature: f32::MAX, top_p: 1.0, top_k: i32::MAX, min_p: 1.0, seed: Some(u64::MAX) }),
        ),
        ("top_k off", sampled(Sample { top_k: -1, ..HOT })),
        ("the smallest penalties", penalties(-2.0, -2.0, TINY)),
        ("the largest penalties", penalties(2.0, 2.0, 2.0)),
        ("bias bounds", bias(vec![(0, f32::MAX), (1, f32::MIN), (2, TINY), (TOP, -99.1)])),
        ("logprobs 0", extras(SamplingExtras { logprobs: Some(0), ..Default::default() })),
        (
            "logprobs 20",
            extras(SamplingExtras { logprobs: Some(crate::serve_front::MAX_TOP_LOGPROBS), ..Default::default() }),
        ),
        ("an empty salt", Submission { cache_salt: Some(String::new()), ..plain() }),
        ("the longest salt", Submission { cache_salt: Some("\u{1}".repeat(SALT)), ..plain() }),
        ("a salt of wide characters", Submission { cache_salt: Some("\u{1f600}\"\\".repeat(SALT / 6)), ..plain() }),
        (
            "the largest text request",
            Submission {
                input_ids: vec![TOP; (1 << 20) - 2048],
                stop_token_ids: (WIRE_VOCAB - 1024..WIRE_VOCAB).collect(),
                cache_salt: Some("\u{1}".repeat(SALT)),
                sampling: Some(HOT),
                ..bias((0..WIRE_VOCAB).map(|t| (t, -f32::MIN_POSITIVE * (1.0 + t as f32 / 3e5))).collect())
            },
        ),
        ("images", image_request(2, 80, 100)),
    ]
}

/// One value past each bound.
fn refused() -> Vec<(&'static str, Submission)> {
    let one = |x: SamplingExtras| extras(x);
    vec![
        ("no prompt", Submission { input_ids: vec![], ..plain() }),
        ("a prompt token", Submission { input_ids: vec![1, WIRE_VOCAB], ..plain() }),
        ("a stop token", Submission { stop_token_ids: vec![1, WIRE_VOCAB], ..plain() }),
        ("a stop token far out", Submission { stop_token_ids: vec![u32::MAX], ..plain() }),
        ("no output", Submission { max_new_tokens: 0, ..plain() }),
        ("min_new_tokens", Submission { min_new_tokens: 5, ..plain() }),
        ("a rank", Submission { routed_rank: Some(RANKS as u8), ..plain() }),
        ("temperature 0", sampled(Sample { temperature: 0.0, ..HOT })),
        ("temperature", sampled(Sample { temperature: f32::INFINITY, ..HOT })),
        ("temperature NaN", sampled(Sample { temperature: f32::NAN, ..HOT })),
        ("top_p 0", sampled(Sample { top_p: 0.0, ..HOT })),
        ("top_p", sampled(Sample { top_p: 1.1, ..HOT })),
        ("min_p", sampled(Sample { min_p: 1.1, ..HOT })),
        ("min_p NaN", sampled(Sample { min_p: f32::NAN, ..HOT })),
        ("frequency_penalty", one(SamplingExtras { frequency_penalty: 2.1, ..Default::default() })),
        ("presence_penalty", one(SamplingExtras { presence_penalty: f32::NAN, ..Default::default() })),
        ("repetition_penalty 0", one(SamplingExtras { repetition_penalty: 0.0, ..Default::default() })),
        ("repetition_penalty", one(SamplingExtras { repetition_penalty: 2.1, ..Default::default() })),
        ("a bias token", bias(vec![(WIRE_VOCAB, 1.0)])),
        ("a bias", bias(vec![(1, f32::INFINITY)])),
        ("logprobs", one(SamplingExtras { logprobs: Some(21), ..Default::default() })),
        ("a salt", Submission { cache_salt: Some("s".repeat(SALT + 1)), ..plain() }),
        // Repeated entries: the only way a text request gets past the line limit.
        ("a frame past the line limit", bias(vec![(TOP, -99.1); (MAX_LINE / 20) as usize])),
    ]
}

#[test]
fn every_frame_the_front_end_sends_is_one_the_worker_reads() {
    let (dir, front) = front("taken");
    for tier in [FlushTier::Device, FlushTier::Host, FlushTier::All] {
        // The stand-ins do not answer: only the frames matter here.
        assert!(front.flush_cache(tier, Duration::ZERO).is_err());
    }
    // Rank 0: a constrained request, its first mask, then the masks of a step with drafts.
    let constrained = Submission { stop_token_ids: vec![TOP], min_new_tokens: 1, routed_rank: Some(0), ..plain() };
    let first = front.submit_constrained(constrained.clone(), Box::new(()), Box::new(Quiet)).unwrap();
    front.submit_constrained(Submission { routed_rank: Some(6), ..constrained }, Box::new(()), Box::new(Quiet)).unwrap();
    let cases = taken();
    let mut submits = 2;
    let mut bounds = std::collections::HashMap::new();
    for (name, request) in cases {
        let bound = crate::serve_front::frame_bound(&request);
        let key = front.submit(request, Box::new(Quiet)).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        submits += 1;
        assert!(bound <= MAX_LINE, "{name}: {bound}");
        bounds.insert(key, bound);
        front.cancel_request(key);
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !sent(&dir).iter().any(|l| l.contains("\"op\":\"mask\"")) {
        assert!(std::time::Instant::now() < deadline && front.healthy(), "no mask frame: {:?}", front.failure());
        std::thread::sleep(Duration::from_millis(20));
    }
    front.cancel_request(first);
    assert!(front.healthy(), "{:?}", front.failure());
    front.stop(Duration::from_secs(30));
    let mut ops = std::collections::BTreeMap::new();
    for line in sent(&dir) {
        let v: Value = serde_json::from_str(&line).unwrap();
        let shown: String = line.chars().take(200).collect();
        assert!((line.len() as u64) < MAX_LINE, "{} bytes: {shown}", line.len());
        if let (Some("submit"), Some(&bound)) = (v["op"].as_str(), v["key"].as_u64().and_then(|k| bounds.get(&k))) {
            assert!((line.len() as u64) < bound, "{} bytes, bound {bound}: {shown}", line.len());
        }
        if let Err(e) = parse(&v) {
            panic!("{e}: {shown}");
        }
        *ops.entry(v["op"].as_str().unwrap().to_owned()).or_insert(0) += 1;
    }
    assert_eq!((ops["submit"], ops["flush"], ops["mask"], ops["stop"]), (submits, 3 * RANKS, 1, RANKS), "{ops:?}");
    assert!(ops["cancel"] >= submits - 1, "{ops:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_request_the_worker_cannot_read_is_refused_alone_and_nothing_is_sent() {
    let (dir, front) = front("refused");
    for (name, request) in refused() {
        let answer = front.submit(request, Box::new(Quiet));
        assert!(matches!(answer, Err(Refusal::Invalid(_))), "{name}: {answer:?}");
        assert!(front.healthy(), "{name}: {:?}", front.failure());
    }
    let load = front.load();
    assert_eq!((load.requests.iter().sum::<usize>(), load.reserved.iter().sum::<u64>()), (0, 0));
    // The service still takes the next request.
    front.submit(plain(), Box::new(Quiet)).unwrap();
    front.stop(Duration::from_secs(30));
    assert_eq!(sent(&dir).iter().filter(|l| l.contains("\"op\":\"submit\"")).count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A refusal that still comes from the rank ends its request alone, as the request's fault; the
/// key, the place on the rank and the matcher are free again.
#[test]
fn a_refusal_of_the_rank_ends_only_its_request() {
    struct Ends(std::sync::mpsc::Sender<Finish>);
    impl EventSink for Ends {
        fn tokens(&mut self, _: &[u32], _: Option<&[TokenLogprob]>) {}
        fn end(&mut self, finish: Finish, _: u32, _: u32) {
            let _ = self.0.send(finish);
        }
    }
    let (dir, front) = front_with("rank", REFUSES);
    let on0 = || Submission { routed_rank: Some(0), ..plain() };
    let (tx, ends) = std::sync::mpsc::channel();
    front.submit(on0(), Box::new(Ends(tx.clone()))).unwrap();
    front.submit_constrained(on0(), Box::new(()), Box::new(Ends(tx))).unwrap();
    for _ in 0..2 {
        match ends.recv_timeout(Duration::from_secs(60)).unwrap() {
            Finish::Error(e) => assert_eq!(e, format!("{}stop token outside the vocabulary", crate::serve_front::REFUSED_PREFIX)),
            other => panic!("{other:?}"),
        }
    }
    assert!(front.healthy(), "{:?}", front.failure());
    let load = front.load();
    assert_eq!((load.requests.iter().sum::<usize>(), load.reserved.iter().sum::<u64>()), (0, 0));
    front.submit(on0(), Box::new(Quiet)).unwrap();
    assert!(front.healthy(), "{:?}", front.failure());
    front.stop(Duration::from_secs(30));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The reader goes on past a submission it cannot take, whatever is wrong with it, and stops
/// only at a line that is no frame of the protocol.
#[test]
fn a_submission_the_rank_cannot_take_does_not_end_its_reader() {
    let submit = |field: &str, value: Value| {
        let mut v = json!({"op":"submit","key":7,"input_ids":[1],"max_new_tokens":4});
        v[field] = value;
        v
    };
    let bad = [
        submit("stop_token_ids", json!([WIRE_VOCAB])),
        submit("input_ids", json!([WIRE_VOCAB])),
        submit("input_ids", json!([])),
        submit("max_new_tokens", json!(0)),
        submit("min_new_tokens", json!(5)),
        submit("cache_salt", json!("s".repeat(SALT + 1))),
        submit("sampling", json!({"temperature": 1.0})),
        submit("extras", json!({"logprobs": 1})),
        submit("grammar", json!("AAAA")),
        submit("unknown", json!(1)),
    ];
    let mut text = String::new();
    for v in &bad {
        text += &format!("{v}\n");
    }
    // Every field is good, the line is too long.
    let long = " ".repeat(MAX_LINE as usize);
    text += &format!("{}{long}\n", submit("max_new_tokens", json!(8)));
    text += &format!("{}\n", submit("max_new_tokens", json!(9)));
    text += "{\"op\":\"cancel\",\"key\":3}\n";
    let read = |text: String| {
        let (tx, rx) = channel();
        read_lines(&mut std::io::Cursor::new(text), parse_inbound, &tx);
        drop(tx);
        rx.into_iter().collect::<Vec<_>>()
    };
    let mut frames = read(text).into_iter();
    for v in &bad {
        let frame = frames.next().unwrap();
        assert!(matches!(&frame, Ok(Inbound::Refused { key: 7, reason }) if !reason.is_empty()), "{}", v.to_string().chars().take(120).collect::<String>());
    }
    assert!(matches!(frames.next(), Some(Ok(Inbound::Refused { key: 7, reason })) if reason.contains("oversized")));
    assert!(matches!(frames.next(), Some(Ok(Inbound::Submit { key: 7, count: 9, .. }))));
    assert!(matches!(frames.next(), Some(Ok(Inbound::Cancel { key: 3 }))));
    assert!(matches!(frames.next(), Some(Err(e)) if e.to_string().contains("disconnected")));
    // The rest is the protocol itself: the reader ends at the first such line.
    for broken in ["not json", "{\"op\":\"submit\"}", "{\"op\":\"pause\"}", "{\"op\":\"mask\",\"key\":1,\"epoch\":1,\"rows\":[]}"] {
        let frames = read(format!("{broken}\n{}\n", submit("max_new_tokens", json!(9))));
        assert!(matches!(&frames[..], [Err(_)]), "{broken}");
    }
}

/// The parser's own bounds: what the refusals above stand for.
#[test]
fn the_worker_does_not_read_what_the_front_end_refuses() {
    let frame = |field: &str, value: Value| {
        let mut v = json!({"op":"submit","key":1,"input_ids":[1],"max_new_tokens":4});
        v[field] = value;
        v
    };
    assert!(reads(&frame("stop_token_ids", json!([TOP]))));
    for bad in [
        frame("input_ids", json!([WIRE_VOCAB])),
        frame("stop_token_ids", json!([WIRE_VOCAB])),
        frame("cache_salt", json!("s".repeat(SALT + 1))),
        frame("min_new_tokens", json!(5)),
        frame("max_new_tokens", json!(0)),
        frame("grammar", json!("AAAA")),
        frame("extras", json!({"logprobs": 1})),
    ] {
        assert!(!reads(&bad), "{}", bad.to_string().chars().take(120).collect::<String>());
    }
}

/// A request with `n` images of `rows` x `cols` image tokens.
fn image_request(n: usize, rows: u32, cols: u32) -> Submission {
    use crate::serve_vision::{ImageLayout, ImagePayload, IMAGE_END, IMAGE_FACTOR, IMAGE_PAD, IMAGE_START};
    let mut input_ids = vec![1];
    let mut images = Vec::new();
    for _ in 0..n {
        let begin = input_ids.len() as u32;
        input_ids.push(IMAGE_START);
        input_ids.extend(std::iter::repeat_n(IMAGE_PAD, (rows * cols) as usize));
        input_ids.push(IMAGE_END);
        let layout = ImageLayout { height: rows * IMAGE_FACTOR, width: cols * IMAGE_FACTOR, begin, end: input_ids.len() as u32 };
        images.push(ImagePayload { layout, hash: "0".repeat(64), rgb: vec![7; layout.rgb_bytes()] });
    }
    Submission { input_ids, images, ..plain() }
}

/// The largest request there is, eight images of the largest size in a prompt that fills the context:
/// the front end takes it and the worker reads it.
#[test]
fn eight_of_the_largest_images_do_not_end_the_service() {
    let (dir, front) = front("images");
    let mut largest = image_request(crate::serve_vision::MAX_IMAGES_PER_REQUEST, 80, 100);
    assert!(largest.images.iter().all(|i| i.layout.patches() == crate::serve_vision::MAX_IMAGE_PATCHES));
    largest.input_ids.resize((1 << 20) - 128, TOP);
    let answer = front.submit(largest, Box::new(Quiet));
    assert!(answer.is_ok(), "{answer:?}");
    front.submit(plain(), Box::new(Quiet)).unwrap();
    assert!(front.healthy(), "{:?}", front.failure());
    front.stop(Duration::from_secs(60));
    let submits: Vec<String> = sent(&dir).into_iter().filter(|l| l.contains("\"op\":\"submit\"")).collect();
    assert_eq!(submits.len(), 2);
    for line in submits {
        assert!((line.len() as u64) < MAX_LINE, "{} bytes", line.len());
        assert!(reads(&serde_json::from_str(&line).unwrap()));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
