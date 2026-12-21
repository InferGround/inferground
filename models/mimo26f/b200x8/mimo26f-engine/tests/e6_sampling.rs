//! Sampling tests.
//!
//! The sampler is a host reference path, so every property the sampling spec names is pinned here:
//! the official defaults, parameter validation, seed reproducibility, greedy equivalence,
//! the top-k and top-p boundaries, and the f64 mass normalisation. The PRNG is the
//! in-house `xorshift64*` documented in `sampling.rs`; a same-seed stream is reproducible
//! here but is deliberately not claimed to match any upstream generator.

use mimo26f_engine::sampling::{
    argmax, nucleus_distribution, xorshift64_star, Sampler, SamplingParams, OFFICIAL_TEMPERATURE,
    OFFICIAL_TOP_P,
};

/// A small logits row with distinct values; index 0 is the argmax.
fn row() -> Vec<f32> {
    vec![2.0, 1.0, 0.5, 0.0, -1.0]
}

#[test]
fn official_defaults_are_the_generation_config_values() {
    let params = SamplingParams::official();
    // generation_config.json:9 temperature 1.0, :10 top_p 0.95, no top_k key.
    assert_eq!(params.temperature, OFFICIAL_TEMPERATURE);
    assert_eq!(params.top_p, OFFICIAL_TOP_P);
    assert_eq!(params.temperature, 1.0);
    assert_eq!(params.top_p, 0.95);
    assert_eq!(params.top_k, 0, "0 means top_k disabled");
    assert_eq!(SamplingParams::default(), params);
    params.validate().expect("the official defaults are valid");
    assert!(!params.is_greedy());
    assert!(SamplingParams::greedy().is_greedy());
    eprintln!(
        "mimo26f-e6-sampling-defaults OK detail=temperature={} top_p={} top_k={} source=generation_config.json",
        params.temperature, params.top_p, params.top_k
    );
}

#[test]
fn validate_refuses_impossible_values() {
    let base = SamplingParams::official();

    let bad_temperature = [
        SamplingParams {
            temperature: -0.25,
            ..base.clone()
        },
        SamplingParams {
            temperature: f32::NAN,
            ..base.clone()
        },
        SamplingParams {
            temperature: f32::INFINITY,
            ..base.clone()
        },
    ];
    for params in bad_temperature {
        let err = params.validate().expect_err("temperature must be refused");
        assert!(
            format!("{err}").contains("temperature"),
            "the error must name temperature: {err}"
        );
    }

    let bad_top_p = [
        SamplingParams {
            top_p: 0.0,
            ..base.clone()
        },
        SamplingParams {
            top_p: -0.5,
            ..base.clone()
        },
        SamplingParams {
            top_p: 1.000_001,
            ..base.clone()
        },
        SamplingParams {
            top_p: f32::NAN,
            ..base.clone()
        },
    ];
    for params in bad_top_p {
        let err = params.validate().expect_err("top_p must be refused");
        assert!(
            format!("{err}").contains("top_p"),
            "the error must name top_p: {err}"
        );
    }

    let err = SamplingParams {
        top_k: -1,
        ..base.clone()
    }
    .validate()
    .expect_err("a negative top_k must be refused, not read as disabled");
    assert!(
        format!("{err}").contains("top_k"),
        "the error must name top_k: {err}"
    );

    // The boundary values themselves are valid.
    SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: u64::MAX,
    }
    .validate()
    .expect("the closed boundaries are valid");

    let err = Sampler::new(SamplingParams {
        top_p: 2.0,
        ..base
    })
    .expect_err("Sampler::new validates too");
    assert!(format!("{err}").contains("top_p"));
}

#[test]
fn same_seed_reproduces_the_draw_sequence() {
    let params = SamplingParams {
        seed: 0xDEAD_BEEF,
        ..SamplingParams::official()
    };
    let mut a = Sampler::new(params.clone()).expect("sampler a");
    let mut b = Sampler::new(params.clone()).expect("sampler b");
    let mut c = Sampler::new(SamplingParams {
        seed: 0xDEAD_BEF0,
        ..params
    })
    .expect("sampler c");
    let mut seq_a = Vec::new();
    let mut seq_b = Vec::new();
    let mut seq_c = Vec::new();
    for _ in 0..128 {
        seq_a.push(a.sample(&row()).expect("a draw"));
        seq_b.push(b.sample(&row()).expect("b draw"));
        seq_c.push(c.sample(&row()).expect("c draw"));
    }
    assert_eq!(seq_a, seq_b, "the same seed must reproduce the same stream");
    assert_ne!(seq_a, seq_c, "a different seed must give a different stream");
    assert_eq!(a.draws(), 128);
    eprintln!(
        "mimo26f-e6-sampling-seed OK detail=seed=0xDEADBEEF draws=128 first8={:?}",
        &seq_a[..8]
    );
}

#[test]
fn temperature_zero_is_bit_identical_to_argmax() {
    let mut sampler = Sampler::new(SamplingParams::greedy()).expect("greedy sampler");
    let rows: Vec<Vec<f32>> = vec![
        row(),
        vec![1.0, 1.0, 1.0, 1.0],
        vec![5.0, 5.0, 0.0],
        vec![-3.0, -2.0, -2.0, -9.0],
        vec![0.0],
    ];
    for logits in rows {
        let want = argmax(&logits).expect("argmax");
        for _ in 0..8 {
            let got = sampler.sample(&logits).expect("greedy draw");
            assert_eq!(
                got, want,
                "temperature 0 must be the exact argmax of {logits:?}"
            );
        }
    }
    // The tie rule is the low index, not any maximum.
    assert_eq!(argmax(&[5.0, 5.0, 0.0]).unwrap(), 0);
    assert_eq!(argmax(&[-3.0, -2.0, -2.0, -9.0]).unwrap(), 1);
    eprintln!("mimo26f-e6-sampling-greedy OK detail=ties=lowest_index draws=40");
}

#[test]
fn top_p_one_reaches_the_full_support() {
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        seed: 7,
    };
    let dist = nucleus_distribution(&row(), &params).expect("distribution");
    assert_eq!(dist.len(), row().len(), "top_p 1.0 keeps the whole support");
    let mut sampler = Sampler::new(params).expect("sampler");
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..4000 {
        seen.insert(sampler.sample(&row()).expect("draw"));
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4],
        "every token with non-zero mass must be reachable at top_p 1.0"
    );
    eprintln!("mimo26f-e6-sampling-topp-one OK detail=support=5 draws=4000");
}

#[test]
fn a_tiny_top_p_keeps_only_the_argmax_token() {
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1e-9,
        top_k: 0,
        seed: 3,
    };
    let dist = nucleus_distribution(&row(), &params).expect("distribution");
    assert_eq!(dist.len(), 1, "a tiny top_p keeps exactly one token");
    assert_eq!(dist[0].0, 0);
    assert!((dist[0].1 - 1.0).abs() <= 1e-12, "the single mass is 1");
    let mut sampler = Sampler::new(params).expect("sampler");
    for _ in 0..64 {
        assert_eq!(sampler.sample(&row()).expect("draw"), 0);
    }
    eprintln!("mimo26f-e6-sampling-topp-tiny OK detail=support=1 token=0");
}

#[test]
fn top_k_limits_the_support() {
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 2,
        seed: 11,
    };
    let dist = nucleus_distribution(&row(), &params).expect("distribution");
    assert_eq!(dist.len(), 2);
    assert_eq!((dist[0].0, dist[1].0), (0, 1));
    let mut sampler = Sampler::new(params).expect("sampler");
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..200 {
        seen.insert(sampler.sample(&row()).expect("draw"));
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        vec![0, 1],
        "top_k 2 must exclude the tail"
    );
    eprintln!("mimo26f-e6-sampling-topk OK detail=top_k=2 support=[0, 1]");
}

#[test]
fn nucleus_mass_sums_to_one_in_f64() {
    for params in [
        SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            seed: 0,
        },
        SamplingParams {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 3,
            seed: 0,
        },
        SamplingParams {
            temperature: 2.5,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
        },
    ] {
        let dist = nucleus_distribution(&row(), &params).expect("distribution");
        let mass: f64 = dist.iter().map(|(_, p)| *p).sum();
        assert!(
            (mass - 1.0).abs() <= 1e-12,
            "the renormalised mass must be 1 within 1e-12, got {mass} for {params:?}"
        );
        assert!(
            dist.windows(2).all(|w| w[0].1 >= w[1].1),
            "the support must be in descending order: {dist:?}"
        );
        assert!(
            dist.windows(2).all(|w| w[0].0 < w[1].0 || w[0].1 > w[1].1),
            "ties must be ordered by ascending index: {dist:?}"
        );
    }
    eprintln!("mimo26f-e6-sampling-mass OK detail=tolerance=1e-12 cases=3");
}

#[test]
fn empty_logits_is_refused() {
    let err = argmax(&[]).expect_err("empty logits must be refused");
    assert!(format!("{err}").contains("empty"), "{err}");
    let mut sampler = Sampler::new(SamplingParams::official()).expect("sampler");
    let err = sampler.sample(&[]).expect_err("empty logits must be refused");
    assert!(format!("{err}").contains("empty"), "{err}");
}

#[test]
fn non_finite_logits_are_refused_by_index() {
    for (logits, index) in [
        (vec![0.0, f32::NAN, 1.0], 1usize),
        (vec![0.0, 1.0, f32::NEG_INFINITY], 2),
        (vec![f32::INFINITY, 0.0], 0),
    ] {
        let mut sampler = Sampler::new(SamplingParams::official()).expect("sampler");
        let err = sampler
            .sample(&logits)
            .expect_err("non-finite logits must be refused");
        let text = format!("{err}");
        assert!(
            text.contains(&format!("logits[{index}]")),
            "the error must name the offending index: {text}"
        );
    }
}

#[test]
fn seed_zero_still_produces_a_stream() {
    let mut sampler = Sampler::new(SamplingParams {
        seed: 0,
        ..SamplingParams::official()
    })
    .expect("sampler");
    let first = sampler.sample(&row()).expect("draw");
    let mut changed = false;
    for _ in 0..16 {
        if sampler.sample(&row()).expect("draw") != first {
            changed = true;
        }
    }
    assert!(changed, "a zero seed must not collapse into one token");
}

#[test]
fn nucleus_distribution_refuses_the_greedy_arm() {
    let err = nucleus_distribution(&row(), &SamplingParams::greedy())
        .expect_err("temperature 0 has no nucleus");
    assert!(format!("{err}").contains("temperature 0"), "{err}");
}

#[test]
fn xorshift_stream_matches_its_published_shape() {
    // A fixed state pins the generator itself, so a future replacement is a visible
    // change rather than a silent re-stream.
    let mut state = 1u64;
    let first = xorshift64_star(&mut state);
    assert_eq!(first, 5_180_492_295_206_395_165);
    assert_eq!(state, 33_554_433);
    assert_ne!(state, 1);
    // The generator is a bijection on non-zero states: no short cycle after a few steps.
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..1000 {
        seen.insert(xorshift64_star(&mut state));
    }
    assert_eq!(seen.len(), 1000, "1000 steps must not repeat");
    eprintln!("mimo26f-e6-sampling-prng OK detail=xorshift64_star first={first} draws=1000");
}
