//! Pro F32/head/norm/HC/SwiGLU qualification, with original K0 ABI replays.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("ig-pro-control requires Linux");
    std::process::exit(1);
}
#[cfg(target_os = "linux")]
fn main() {
    if let Err(e) = run() {
        eprintln!("ig-pro-control: {e}");
        std::process::exit(1);
    }
}
#[cfg(target_os = "linux")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use ig_engine::{
        pro_swiglu, ProBf16Activation, ProCheckpoint, ProF32Activation, ProF32Matrix, ProHcContext,
        ProHcRole, ProRank, ProRmsNorm,
    };
    use ig_kernels::DeviceBuf;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::Arc;
    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    fn hash(bytes: &[u8]) -> Result<String> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("sha256sum")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .ok_or("hash stdin absent")?
            .write_all(bytes)?;
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err("hash failed".into());
        }
        let s = String::from_utf8(out.stdout)?;
        let x = s.split_whitespace().next().ok_or("hash output absent")?;
        if x.len() != 64 || !x.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err("bad SHA256 output".into());
        }
        Ok(x.to_string())
    }
    fn bf16(bytes: &[u8]) -> Result<Vec<u8>> {
        let mut result = Vec::with_capacity(bytes.len());
        for b in bytes.as_chunks::<2>().0 {
            let value = u16::from_le_bytes(*b);
            if value & 0x7f80 == 0x7f80 {
                return Err("nonfinite BF16 output".into());
            }
            result.extend_from_slice(&(if value & 0x7fff == 0 { 0 } else { value }).to_le_bytes());
        }
        Ok(result)
    }
    fn f32_bytes(bits: &[u32]) -> Result<Vec<u8>> {
        let mut result = Vec::with_capacity(bits.len() * 4);
        for value in bits {
            if value & 0x7f800000 == 0x7f800000 {
                return Err("nonfinite F32 output".into());
            }
            result.extend_from_slice(
                &(if value & 0x7fffffff == 0 { 0 } else { *value }).to_le_bytes(),
            );
        }
        Ok(result)
    }
    fn read(buf: &DeviceBuf) -> Result<Vec<u8>> {
        let mut bytes = vec![0; buf.bytes()];
        buf.read(0, &mut bytes)?;
        Ok(bytes)
    }
    fn upload(bytes: &[u8]) -> Result<DeviceBuf> {
        let mut out = DeviceBuf::alloc(bytes.len())?;
        out.write(0, bytes)?;
        Ok(out)
    }
    fn fixture(rows: usize, cols: usize, kind: &str) -> Vec<u8> {
        let mut bytes = vec![0; rows * cols * 2];
        for row in 0..rows {
            match kind {
                "onehot" => {
                    let col = (row * 7919 + 3) % cols;
                    let bits = if row % 2 == 0 { 0x3f80u16 } else { 0xbf80u16 };
                    bytes[(row * cols + col) * 2..(row * cols + col) * 2 + 2]
                        .copy_from_slice(&bits.to_le_bytes());
                }
                "signs" => {
                    for col in 0..cols {
                        let bits = if (row + col) % 2 == 0 {
                            0x3f80u16
                        } else {
                            0xbf80u16
                        };
                        bytes[(row * cols + col) * 2..(row * cols + col) * 2 + 2]
                            .copy_from_slice(&bits.to_le_bytes());
                    }
                }
                "random" => {
                    for col in 0..cols {
                        let i = row * cols + col;
                        let bits = ((if i.is_multiple_of(3) { 0x8000 } else { 0 })
                            + (119 + i % 7) * 128
                            + (i * 37 + 11) % 128) as u16;
                        bytes[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                "hc" => {
                    for stream in 0..4 {
                        let col = stream * 7168 + (row * 211 + stream * 17 + 3) % 7168;
                        let bits = if (row + stream) % 2 == 0 {
                            0x3f80u16
                        } else {
                            0xbf80u16
                        };
                        bytes[(row * cols + col) * 2..(row * cols + col) * 2 + 2]
                            .copy_from_slice(&bits.to_le_bytes());
                    }
                }
                _ => {}
            }
        }
        bytes
    }
    fn hc_replay(
        ctx: &ProHcContext,
        input: &ProBf16Activation,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let wide = input.widen_f32()?;
        let m = input.rows;
        let n = ctx.function().n();
        let mut raw = DeviceBuf::alloc(m * n * 4)?;
        let launch = ig_kernels::matmul_f32(
            &mut raw,
            ctx.function().buffer(),
            wide.buffer(),
            28672,
            n as u32,
            m as u32,
        );
        let done = ig_kernels::sync_per_thread();
        launch?;
        done?;
        let mut padded = None;
        if n == 4 {
            let small = read(&raw)?;
            let mut full = vec![0; m * 24 * 4];
            for row in 0..m {
                full[row * 96..row * 96 + 16].copy_from_slice(&small[row * 16..row * 16 + 16]);
            }
            padded = Some(upload(&full)?);
        }
        let dot = padded.as_ref().unwrap_or(&raw);
        let mut post = DeviceBuf::alloc(m * 16)?;
        let mut comb = DeviceBuf::alloc(m * 64)?;
        let mut out = DeviceBuf::alloc(m * 7168 * 2)?;
        let p = ctx.params();
        let launch = ig_kernels::mhc_pre_prenorm(
            &mut post,
            &mut comb,
            &mut out,
            dot,
            input.buffer(),
            ctx.scale_buffer(),
            ctx.base_buffer(),
            m as u32,
            7168,
            p.norm_eps,
            p.hc_eps,
            p.hc_eps,
            2.0,
            p.hc_iters,
        );
        let done = ig_kernels::sync_per_thread();
        launch?;
        done?;
        Ok((read(&out)?, read(&post)?, read(&comb)?))
    }
    let mut checkpoint = std::env::var_os("IG_PRO_CHECKPOINT").map(PathBuf::from);
    let mut rank_id = 0;
    let mut report = None;
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() % 2 != 0 {
        return Err("arguments require values".into());
    }
    for pair in args.as_chunks::<2>().0 {
        match pair[0].as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(&pair[1])),
            "--rank" => rank_id = pair[1].parse()?,
            "--report" => report = Some(PathBuf::from(&pair[1])),
            _ => return Err("unknown argument".into()),
        }
    }
    let checkpoint = checkpoint.ok_or("--checkpoint DIR (or IG_PRO_CHECKPOINT) is required")?;
    let source = Arc::new(ProCheckpoint::open(&checkpoint)?);
    let rank = ProRank::new(rank_id, 8)?;
    let reserve = 16u64 << 30;
    ig_kernels::set_device(0)?;
    let mut f32_matrices = Vec::new();
    let mut norms = Vec::new();
    let mut hc = Vec::new();
    let mut silu = Vec::new();
    let mut alias_rejections = 0;
    let mut short_rejections = 0;
    let mut wrong_shape_rejections = 0;
    let mut matrix_names = vec!["head.weight".to_string(), "hc_head_fn".to_string()];
    for layer in [0, 2, 3, 4] {
        matrix_names.extend([
            format!("layers.{layer}.hc_attn_fn"),
            format!("layers.{layer}.hc_ffn_fn"),
        ]);
    }
    for name in matrix_names {
        let matrix = ProF32Matrix::load(Arc::clone(&source), rank, &name, 0, reserve)?;
        let (n, k) = (matrix.n(), matrix.k());
        let mut cases = Vec::new();
        for m in [1, 8, 64, 128] {
            let input = fixture(m, k, "onehot");
            let wide = ProBf16Activation::upload(&input, m, k, 0, reserve)?.widen_f32()?;
            let out = matrix.apply(&wide)?.read_bits()?;
            cases.push(json!({"m":m,"input_bf16_sha256":hash(&input)?,"canonical_f32_sha256":hash(&f32_bytes(&out)?)?}));
            if m == 8 {
                let mut alias = DeviceBuf::from_dev_ptr(matrix.buffer().ptr() as *mut _, m * n * 4);
                if matrix.apply_into(&wide, &mut alias).is_ok() {
                    return Err("F32 alias accepted".into());
                }
                alias_rejections += 1;
                let mut short = DeviceBuf::alloc(m * n * 4 - 1)?;
                if matrix.apply_into(&wide, &mut short).is_ok() {
                    return Err("F32 short accepted".into());
                }
                short_rejections += 1;
            }
        }
        let input = fixture(8, k, "random");
        let wide = ProBf16Activation::upload(&input, 8, k, 0, reserve)?.widen_f32()?;
        let actual = matrix.apply(&wide)?.read_bits()?;
        let mut direct = DeviceBuf::alloc(8 * n * 4)?;
        let launch = ig_kernels::matmul_f32(
            &mut direct,
            matrix.buffer(),
            wide.buffer(),
            k as u32,
            n as u32,
            8,
        );
        let done = ig_kernels::sync_per_thread();
        launch?;
        done?;
        let bytes: Vec<_> = actual.iter().flat_map(|v| v.to_le_bytes()).collect();
        if bytes != read(&direct)? {
            return Err("F32 ABI replay mismatch".into());
        }
        let wrong = ProF32Activation::upload(&vec![0; (k + 1) * 4], 1, k + 1, 0, reserve)?;
        if matrix.apply(&wrong).is_ok() {
            return Err("F32 wrong input accepted".into());
        }
        wrong_shape_rejections += 1;
        f32_matrices.push(json!({"source":name,"shape":[n,k],"source_bytes":matrix.source_bytes(),"resident_bytes":matrix.resident_bytes(),
            "explicit_bf16_widening":matrix.explicitly_widened_bf16(),"cases":cases,"random_direct_abi_byte_equal":true}));
    }
    let mut norm_names = vec!["norm.weight".to_string()];
    for layer in [0, 2, 3, 4] {
        for role in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
            "attn.compressor.norm.weight",
        ] {
            norm_names.push(format!("layers.{layer}.{role}"));
        }
        if layer == 2 || layer == 4 {
            norm_names.push(format!(
                "layers.{layer}.attn.indexer.compressor.norm.weight"
            ));
        }
    }
    for name in norm_names {
        let norm = ProRmsNorm::load(Arc::clone(&source), rank, &name, 0, reserve)?;
        let dim = norm.dim();
        let mut cases = Vec::new();
        for m in [1, 8, 64, 128] {
            for kind in ["zeros", "signs"] {
                let input = fixture(m, dim, kind);
                let a = ProBf16Activation::upload(&input, m, dim, 0, reserve)?;
                let out = norm.apply_bf16(&a)?.read_bytes()?;
                cases.push(json!({"m":m,"kind":kind,"input_bf16_sha256":hash(&input)?,"canonical_bf16_sha256":hash(&bf16(&out)?)?}));
            }
        }
        let input = fixture(8, dim, "random");
        let wide = ProBf16Activation::upload(&input, 8, dim, 0, reserve)?.widen_f32()?;
        let actual = norm.apply_f32(&wide)?.read_bits()?;
        let mut direct = DeviceBuf::alloc(8 * dim * 4)?;
        let launch = ig_kernels::rms_norm(
            &mut direct,
            wide.buffer(),
            norm.buffer(),
            dim as u32,
            8,
            norm.epsilon(),
        );
        let done = ig_kernels::sync_per_thread();
        launch?;
        done?;
        if actual
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
            != read(&direct)?
        {
            return Err("norm ABI replay mismatch".into());
        }
        let mut alias = DeviceBuf::from_dev_ptr(wide.buffer().ptr() as *mut _, 8 * dim * 4);
        if norm.apply_f32_into(&wide, &mut alias).is_ok() {
            return Err("norm alias accepted".into());
        }
        alias_rejections += 1;
        let mut short = DeviceBuf::alloc(8 * dim * 4 - 1)?;
        if norm.apply_f32_into(&wide, &mut short).is_ok() {
            return Err("norm short accepted".into());
        }
        short_rejections += 1;
        let wrong = ProBf16Activation::upload(&vec![0; dim * 2 + 2], 1, dim + 1, 0, reserve)?;
        if norm.apply_bf16(&wrong).is_ok() {
            return Err("norm wrong input accepted".into());
        }
        wrong_shape_rejections += 1;
        norms.push(json!({"source":name,"dim":dim,"eps":norm.epsilon(),"cases":cases,"random_direct_abi_byte_equal":true}));
    }
    let mut roles = vec![ProHcRole::Head];
    for layer in [0, 2, 3, 4] {
        roles.extend([ProHcRole::Attention(layer), ProHcRole::Ffn(layer)]);
    }
    let mut wrong_hc_rejections = 0;
    for role in roles {
        let ctx = ProHcContext::load(Arc::clone(&source), rank, role, 0, reserve)?;
        let mut cases = Vec::new();
        for m in [1, 8, 64, 128] {
            let input = fixture(m, 28672, "hc");
            let a = ProBf16Activation::upload(&input, m, 28672, 0, reserve)?;
            let pre = ctx.pre(&a)?;
            let actual = pre.activation.read_bytes()?;
            let (direct, post, comb) = hc_replay(&ctx, &a)?;
            if actual != direct
                || read(pre.gates.post_buffer())? != post
                || read(pre.gates.comb_buffer())? != comb
            {
                return Err("HC pre ABI replay mismatch".into());
            }
            let mut entry = json!({"m":m,"input_bf16_sha256":hash(&input)?,"canonical_pre_bf16_sha256":hash(&bf16(&actual)?)?,
                "pre_direct_abi_byte_equal":true});
            if role != ProHcRole::Head {
                let block =
                    ProBf16Activation::upload(&fixture(m, 7168, "signs"), m, 7168, 0, reserve)?;
                let actual = ctx.post(&block, &pre.gates)?.read_bytes()?;
                let mut direct = DeviceBuf::alloc(m * 28672 * 2)?;
                let launch = ig_kernels::mhc_post(
                    &mut direct,
                    block.buffer(),
                    a.buffer(),
                    pre.gates.post_buffer(),
                    pre.gates.comb_buffer(),
                    m as u32,
                    7168,
                );
                let done = ig_kernels::sync_per_thread();
                launch?;
                done?;
                if actual != read(&direct)? {
                    return Err("HC post ABI replay mismatch".into());
                }
                entry["canonical_post_bf16_sha256"] = json!(hash(&bf16(&actual)?)?);
                entry["post_direct_abi_byte_equal"] = json!(true);
                if m == 8 {
                    let other_role = match role {
                        ProHcRole::Attention(layer) => ProHcRole::Ffn(layer),
                        ProHcRole::Ffn(layer) => ProHcRole::Attention(layer),
                        ProHcRole::Head | ProHcRole::NextnHead => return Err("unexpected head post".into()),
                    };
                    let other =
                        ProHcContext::load(Arc::clone(&source), rank, other_role, 0, reserve)?;
                    if other.post(&block, &pre.gates).is_ok() {
                        return Err("foreign HC gates accepted".into());
                    }
                    wrong_hc_rejections += 1;
                }
            }
            cases.push(entry);
        }
        let wrong = ProBf16Activation::upload(&vec![0; 7168 * 2], 1, 7168, 0, reserve)?;
        if ctx.pre(&wrong).is_ok() {
            return Err("HC wrong input accepted".into());
        }
        wrong_shape_rejections += 1;
        hc.push(json!({"function":ctx.function().source_name(),"cases":cases}));
    }
    let wrong = ProBf16Activation::upload(&vec![0; 6143 * 2], 1, 6143, 0, reserve)?;
    if pro_swiglu(&source, &wrong, None).is_ok() {
        return Err("SwiGLU wrong input accepted".into());
    }
    wrong_shape_rejections += 1;
    let input = ProBf16Activation::upload(&vec![0; 6144 * 2], 1, 6144, 0, reserve)?;
    let weight = ProF32Activation::upload(&[0; 8], 1, 2, 0, reserve)?;
    if pro_swiglu(&source, &input, Some(&weight)).is_ok() {
        return Err("SwiGLU wrong weights accepted".into());
    }
    wrong_shape_rejections += 1;
    let mut nonfinite_rejections = 0;
    for bits in [0x7f800000u32, 0xff800000, 0x7fc00001] {
        if ProF32Activation::upload(&bits.to_le_bytes(), 1, 1, 0, reserve).is_ok() {
            return Err("F32 nonfinite input accepted".into());
        }
        nonfinite_rejections += 1;
    }
    let copy_shape = ig_kernels::pro_copy_ops::ProF32RowCopy {
        rows: 2,
        width: 4,
        src_pitch: 24,
        dst_pitch: 4,
        src_column: 3,
    };
    let src = DeviceBuf::alloc(192)?;
    let mut too_short = DeviceBuf::alloc(31)?;
    if ig_kernels::pro_copy_ops::copy_rows(&mut too_short, &src, copy_shape).is_ok() {
        return Err("row copy short accepted".into());
    }
    let mut overlap = DeviceBuf::from_dev_ptr(src.ptr() as *mut _, 32);
    if ig_kernels::pro_copy_ops::copy_rows(&mut overlap, &src, copy_shape).is_ok() {
        return Err("row copy alias accepted".into());
    }
    for (groups, m) in [(1, 1), (1, 8), (1, 64), (1, 128), (48, 128)] {
        let rows = groups * m;
        let mut input = vec![0; rows * 6144 * 2];
        let mut gate = vec![0; rows * 3072 * 4];
        let mut up = vec![0; rows * 3072 * 4];
        let g = [0u16, 0x3f80, 0x4280, 0xc280, 0x3f80, 0xbf80];
        let u = [0x3f00u16, 0x3f81, 0x4280, 0xc280, 0xbf81, 0x3f81];
        for row in 0..rows {
            for col in 0..3072 {
                let i = row * 3072 + col;
                let j = (row + col) % g.len();
                let gb = g[j];
                let ub = u[j];
                input[(row * 6144 + col) * 2..(row * 6144 + col) * 2 + 2]
                    .copy_from_slice(&gb.to_le_bytes());
                input[(row * 6144 + 3072 + col) * 2..(row * 6144 + 3072 + col) * 2 + 2]
                    .copy_from_slice(&ub.to_le_bytes());
                gate[i * 4..i * 4 + 4].copy_from_slice(&((gb as u32) << 16).to_le_bytes());
                up[i * 4..i * 4 + 4].copy_from_slice(&((ub as u32) << 16).to_le_bytes());
            }
        }
        let a = ProBf16Activation::upload(&input, rows, 6144, 0, reserve)?;
        let gdev = upload(&gate)?;
        let udev = upload(&up)?;
        for weighted in [false, true] {
            let values = [0.0f32, 0.37, 0.7, 1.0, 2.5];
            let bytes: Vec<_> = (0..rows)
                .flat_map(|r| values[r % values.len()].to_le_bytes())
                .collect();
            let weight = if weighted {
                Some(ProF32Activation::upload(&bytes, rows, 1, 0, reserve)?)
            } else {
                None
            };
            let actual = pro_swiglu(&source, &a, weight.as_ref())?;
            let actual_bytes = actual.read_bytes()?;
            let mut f32_out = DeviceBuf::alloc(rows * 3072 * 4)?;
            let launch = if let Some(weight) = &weight {
                ig_kernels::swiglu_rows(
                    &mut f32_out,
                    &gdev,
                    &udev,
                    weight.buffer(),
                    3072,
                    rows as u32,
                    10.0,
                    3,
                )
            } else {
                ig_kernels::swiglu(
                    &mut f32_out,
                    &gdev,
                    &udev,
                    (rows * 3072) as u32,
                    10.0,
                    1.0,
                    3,
                )
            };
            let done = ig_kernels::sync_per_thread();
            launch?;
            done?;
            let mut direct = DeviceBuf::alloc(rows * 3072 * 2)?;
            let launch = ig_kernels::pack_bf16(&mut direct, &f32_out, (rows * 3072) as u32);
            let done = ig_kernels::sync_per_thread();
            launch?;
            done?;
            if actual_bytes != read(&direct)? {
                return Err("SwiGLU ABI replay mismatch".into());
            }
            let quant = actual.quantize_fp8(groups, m)?;
            let (q, s) = quant.read_proof()?;
            silu.push(json!({"groups":groups,"m":m,"weighted":weighted,"input_bf16_sha256":hash(&input)?,
                "weight_f32_sha256":if weighted {Some(hash(&bytes)?)}else{None},
                "canonical_bf16_sha256":hash(&bf16(&actual_bytes)?)?,"fp8_sha256":hash(&q)?,"scale_sha256":hash(&s)?,"direct_abi_byte_equal":true}));
        }
    }
    if f32_matrices.len() != 10 || norms.len() != 23 || hc.len() != 9 || silu.len() != 10 {
        return Err("incomplete control qualification".into());
    }
    let result = json!({"rank":rank_id,"device":0,"verdict":"CONTROL_WIRING_PASS_TEACHER_PENDING", "f32_matrices":f32_matrices,
        "norms":norms,"hc":hc,"silu":silu,"alias_rejections":alias_rejections,"short_output_rejections":short_rejections,
        "wrong_shape_rejections":wrong_shape_rejections,"wrong_hc_role_rejections":wrong_hc_rejections,
        "nonfinite_input_rejections":nonfinite_rejections,"row_copy_guard_rejections":2,
        "forward_qualified":false,"performance_qualified":false,"random_cross_backend_quality_qualified":false});
    std::fs::write(
        report.ok_or("--report required")?,
        serde_json::to_vec(&result)?,
    )?;
    println!("CONTROL_WIRING_PASS_TEACHER_PENDING rank={rank_id}");
    Ok(())
}
