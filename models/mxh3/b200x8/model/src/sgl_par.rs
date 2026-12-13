//! G8b P1a: element-wise host loops split over threads, where every output element depends only on its own
//! inputs (no reduction crosses elements), so the result is bitwise the single-thread loop's.
//!
//! Width: up to 16 threads (eight ranks share the host; the 32 kHz resample uses the same cap), fewer for small
//! inputs (at least `MIN_PER_THREAD` elements a thread).

/// Fewest elements a thread is given.
pub const MIN_PER_THREAD: usize = 1 << 16;

/// The default width: the machine's parallelism capped at 16.
pub fn width() -> usize {
    std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).clamp(1, 16)
}

/// Calls `f(start, chunk)` over `out` split into at most `threads` contiguous chunks whose lengths are multiples
/// of `align` (the last takes the rest); `start` is the chunk's first index in `out`. `threads <= 1` (or a small
/// `out`) runs `f(0, out)` on this thread.
pub fn for_chunks<T: Send, F>(out: &mut [T], align: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let align = align.max(1);
    let n = out.len();
    let units = n / align;
    let t = threads.min(n / MIN_PER_THREAD.max(align)).min(units).max(1);
    if t <= 1 {
        f(0, out);
        return;
    }
    let per = units.div_ceil(t) * align;
    std::thread::scope(|s| {
        let f = &f;
        let mut rest = out;
        let mut start = 0;
        while !rest.is_empty() {
            let take = if rest.len() <= per { rest.len() } else { per };
            let (head, tail) = rest.split_at_mut(take);
            let at = start;
            s.spawn(move || f(at, head));
            start += take;
            rest = tail;
        }
    });
}

/// `src.iter().map(f).collect()` on [`width`] threads.
pub fn map<A: Sync, B: Send + Default + Clone, F>(src: &[A], f: F) -> Vec<B>
where
    F: Fn(&A) -> B + Sync,
{
    let mut out = vec![B::default(); src.len()];
    for_chunks(&mut out, 1, width(), |start, chunk| {
        for (d, s) in chunk.iter_mut().zip(&src[start..]) {
            *d = f(s);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_every_index_once_with_aligned_starts() {
        for n in [0usize, 1, 15, 16, 17, 1 << 16, (1 << 18) + 5, (1 << 20) + 13] {
            for align in [1usize, 16, 96] {
                for threads in [1usize, 3, 16] {
                    let mut out = vec![0u32; n];
                    for_chunks(&mut out, align, threads, |start, c| {
                        assert!(start % align == 0 || c.is_empty(), "start {start} align {align}");
                        for (i, v) in c.iter_mut().enumerate() {
                            *v += (start + i) as u32 + 1;
                        }
                    });
                    assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32 + 1), "n {n} align {align} t {threads}");
                }
            }
        }
    }

    #[test]
    fn map_is_the_serial_map() {
        let src: Vec<f32> = (0..(1 << 20) + 7).map(|i| (i as f32).sin()).collect();
        let want: Vec<u32> = src.iter().map(|x| x.to_bits().rotate_left(3)).collect();
        assert_eq!(map(&src, |x| x.to_bits().rotate_left(3)), want);
    }
}
