//! Pure measurement; no Pro forward, attention math or new backend is added.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("ig-pro-shapes requires Linux");
    std::process::exit(1);
}
#[cfg(target_os = "linux")]
fn main() {
    if let Err(e) = run() {
        eprintln!("ig-pro-shapes: {e}");
        std::process::exit(1);
    }
}
#[cfg(target_os = "linux")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use ig_kernels::pro_shape_probe::{fmha_support, sparse_table_shape, topk_probe, ProFmhaShape};
    use serde_json::json;
    let mut rank = None;
    let mut report = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let v = args.next().ok_or("missing value")?;
        match a.as_str() {
            "--rank" => rank = Some(v.parse::<usize>()?),
            "--report" => report = Some(v),
            _ => return Err("unknown option".into()),
        }
    }
    let rank = rank.ok_or("rank required")?;
    if rank >= 8 {
        return Err("rank outside EP8".into());
    }
    ig_kernels::set_device(0)?;
    let mut fmha = Vec::new();
    for batch in [1, 8, 64, 128] {
        for context in [128, 4096, 8320, 1048576] {
            for top_k in [512, 1024] {
                for persistent in [false, true] {
                    for multi in [false, true] {
                        let supported = fmha_support(ProFmhaShape {
                            batch,
                            context,
                            top_k,
                            persistent,
                            multi_ctas: multi,
                        })?;
                        fmha.push(json!({"batch":batch,"context":context,"top_k":top_k,"persistent":persistent,
                "multi_ctas":multi,"supported":supported,"attention_launched":false}));
                    }
                }
            }
        }
    }
    let mut fmha_tables = Vec::new();
    for batch in [1, 8, 64, 128] {
        for table_width in [128, 256, 1152, 8320] {
            for persistent in [false, true] {
                for multi in [false, true] {
                    let shape = sparse_table_shape(batch, table_width, persistent, multi)?;
                    let supported = fmha_support(shape)?;
                    fmha_tables.push(json!({"batch":batch,"table_width":table_width,
                        "fixed_swa_entries":128,"compressed_capacity":table_width-128,
                        "max_seq_kv_parameter":shape.context,"sparse_topk_parameter":shape.top_k,
                        "max_pages_per_seq_parameter":shape.top_k,"persistent":persistent,
                        "multi_ctas":multi,"supported":supported,"attention_launched":false}));
                }
            }
        }
    }
    let mut index = Vec::new();
    for rows in [1, 8, 128, 512, 1024, 2048, 2080, 4096, 16384, 262144] {
        let k = rows.min(1024);
        let p = topk_probe(rows, k)?;
        index.push(json!({"rows":rows,"top_k":k,"budget_fits":p.budget_fits,"blocks_per_row":p.blocks_per_row,
            "selected_set_equal":p.selected_set_equal,"correctness_fixtures":p.correctness_fixtures,"host_fallback":false}));
    }
    let data = json!({"rank":rank,"device":0,"fmha":fmha,"fmha_tables":fmha_tables,"index":index,"verdict":"PRO_SHAPE_AND_TOPK_PROBE_COMPLETE",
        "forward_qualified":false,"performance_qualified":false,"attention_qualified":false,"rope_qat_qualified":false});
    std::fs::write(report.ok_or("report required")?, serde_json::to_vec(&data)?)?;
    println!("PRO_SHAPE_AND_TOPK_PROBE_COMPLETE rank={rank}");
    Ok(())
}
