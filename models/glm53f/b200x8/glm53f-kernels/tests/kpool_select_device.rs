//! GPU test of the exact Top-512 group selection: every row gets the 512 highest scores, the lowest
//! group ids first among equals, in ascending order, launch after launch.
//! Compiles everywhere; run on a CUDA build of a GPU host:
//! `cargo test -p glm53f-kernels --test kpool_select_device -- --ignored`.
#![cfg(target_os = "linux")]

use glm53f_kernels::glm53f::flash_ops::kpool_select_top512;
use glm53f_kernels::host::{DeviceBuf, Event, Stream};

const KEEP: usize = 512;

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
fn dev(bytes: Vec<u8>) -> DeviceBuf {
    let mut buf = DeviceBuf::alloc(bytes.len().max(16)).unwrap();
    buf.write(0, &bytes).unwrap();
    buf
}
fn exact(scores: &[f32]) -> Vec<i32> {
    let mut ids: Vec<i32> = (0..scores.len() as i32).collect();
    ids.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
    ids.truncate(KEEP);
    ids.sort_unstable();
    ids.resize(KEEP, -1);
    ids
}

#[test]
#[ignore = "needs a GPU"]
fn every_row_gets_its_highest_scores() {
    let stream = Stream::new_nonblocking().unwrap();
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    let launches: usize = std::env::var("LAUNCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let (mut rows_seen, mut wrong) = (0usize, 0usize);
    // Groups per row: just over the short path, as in prompts of 2.7, 4, 8, 32 and 128 thousand tokens.
    for groups in [513usize, 668, 1000, 2048, 8192, 32768] {
        let rows = (8 << 20) / groups.max(2048);
        let mut scores = Vec::with_capacity(rows * groups);
        for i in 0..rows * groups {
            // Every fourth row has few distinct scores: ties at the boundary.
            let v = noise.next();
            let row = i / groups;
            scores.push(if row % 4 == 3 { (v % 7) as f32 * 0.25 - 0.75 } else { (v >> 40) as f32 / (1u32 << 20) as f32 - 8.0 });
        }
        let want: Vec<Vec<i32>> = scores.chunks_exact(groups).map(exact).collect();
        let device = dev(scores.iter().flat_map(|x| x.to_le_bytes()).collect());
        let counts = dev((0..rows).flat_map(|_| (groups as i32).to_le_bytes()).collect());
        let (mut bad_rows, mut bad_launches) = (0usize, 0usize);
        // Of the wrong rows: the right groups they lack, and the groups they have in all.
        let (mut lacks, mut most_lacking, mut fewest) = (0usize, 0usize, KEEP);
        for _ in 0..launches {
            let mut out = DeviceBuf::alloc(rows * KEEP * 4).unwrap();
            kpool_select_top512(&stream, &device, &counts, groups, &mut out, rows).unwrap();
            let done = Event::new_disable_timing().unwrap();
            done.record(&stream).unwrap();
            done.sync().unwrap();
            let mut raw = vec![0u8; rows * KEEP * 4];
            out.read(0, &mut raw).unwrap();
            let got: Vec<i32> = raw.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            let before = bad_rows;
            for (g, w) in got.chunks_exact(KEEP).zip(&want) {
                if g != &w[..] {
                    bad_rows += 1;
                    let lacking = w.iter().filter(|id| g.binary_search_by_key(&(**id as u32), |&x| x as u32).is_err()).count();
                    lacks += lacking;
                    most_lacking = most_lacking.max(lacking);
                    fewest = fewest.min(g.iter().filter(|&&id| id >= 0).count());
                }
            }
            bad_launches += usize::from(bad_rows > before);
        }
        let seen = rows * launches;
        println!(
            "SELECT groups={groups} rows={seen} wrong={bad_rows} per_1000={:.4} wrong_launches={bad_launches}/{launches} \
             groups_lacking_mean={:.1} max={most_lacking} fewest_kept={fewest}",
            bad_rows as f64 * 1e3 / seen as f64,
            lacks as f64 / bad_rows.max(1) as f64
        );
        rows_seen += rows * launches;
        wrong += bad_rows;
    }
    println!("SELECT_TOTAL rows={rows_seen} wrong={wrong}");
    assert_eq!(wrong, 0, "rows that did not get their 512 highest scores");
}
