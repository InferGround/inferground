//! G-P5A1-9: the pure device-memory reconciliation gate (sandbox-judgeable).
//!
//! The lease gate reads `cudaMemGetInfo` before/after the device leg and demands the
//! two-sided identity `delta == sum(items) + residual` with every term named *and*
//! `residual == 0` (the listed fixed overhead is permitted, but
//! each item needs a name and a number, so an anonymous residual is red even when it
//! is small - the 2026-09-27 lease left 5515744 B that way). This file judges the
//! arithmetic that backs that demand: the identity itself, the itemisation
//! discipline, the measured runtime-overhead term and the named lines, all without a
//! GPU.
//!
//! The negatives are constructive, not tolerance-based: dropping a named term (even
//! when its bytes are absorbed into the residual, which is exactly the "silently
//! absorbed" failure mode), leaving an anonymous residual, inflating a term, an
//! over-claiming item set, decoupling the delta from the two free readings,
//! duplicating a name and over-reporting the ledger each have to turn the check red.

use hy4_engine::device_mem::{
    check_device_mem_reconciliation, marker_ok, DeviceMemItem, DeviceMemReconciliation,
    B200_DEVICE_BYTES, NVIDIA_SMI_B200_TOTAL_MIB, REQUIRED_ITEMS, RUNTIME_OVERHEAD_ITEM,
};

const MIB: u64 = 1024 * 1024;

/// The anonymous residual the 2026-09-27 lease printed; it is now a *named* item.
const OBSERVED_RUNTIME_OVERHEAD: u64 = 5_515_744;

fn alloc(name: &str, bytes: u64) -> DeviceMemItem {
    DeviceMemItem::alloc(name, bytes)
}

/// The measured items the device leg reports, without the runtime overhead term:
/// exactly the shape `EagerForwardDevice::device_mem_items` produces.
fn measured_items() -> Vec<DeviceMemItem> {
    vec![
        alloc("resident_arena", 28_658_575_540 + hy4_engine::ep8::EP8_BF16_REVERT_EXTRA_BYTES),
        alloc("layer_arena", 9_666_035_712),
        alloc("kv_device", 6_970_992),
        alloc("norm_widen", 1_234_567),
        alloc("rope_tables", 12_582_912),
        alloc("hidden_row", 24_576),
        alloc("logits_row", 619_520),
        alloc("index_carry", 32_768),
        alloc("pinned_uva_ring", 0),
    ]
}

/// A reconciliation whose residual is exactly zero: every live device allocation is
/// itemised, including the measured CUDA-runtime footprint, which is the shape the
/// lease gate wants.
fn reconciled() -> DeviceMemReconciliation {
    let mut items = measured_items();
    items.push(alloc(RUNTIME_OVERHEAD_ITEM, OBSERVED_RUNTIME_OVERHEAD));
    let sum: u64 = items.iter().map(|i| i.bytes as u64).sum();
    let free_before = 190_000_000_000u64;
    let free_after = free_before - sum;
    let mut rec = DeviceMemReconciliation::measure(
        NVIDIA_SMI_B200_TOTAL_MIB * MIB,
        free_before,
        free_before - 28_000_000_000,
        free_before - 38_000_000_000,
        free_after,
        items,
    );
    // The ledger's accounting sum (the value G-P5A1-9 compares with the sandbox plan) is
    // never larger than the arena that holds the slots.
    rec.resident_accounted_bytes = 28_658_575_540 + hy4_engine::ep8::EP8_BF16_REVERT_EXTRA_BYTES;
    rec.arena_peak_bytes = 9_666_035_712;
    rec
}

#[test]
fn p5a1_device_mem_identity_and_itemisation_are_load_bearing() {
    let rec = reconciled();
    check_device_mem_reconciliation(&rec, REQUIRED_ITEMS).expect("the balanced measurement");
    assert_eq!(rec.residual_bytes, 0, "every byte is itemised");

    // The named line round-trips: the printed `items=` field, the printed delta and the
    // printed residual satisfy the same identity a lane script would check.
    let line = rec.named_line();
    let items_field = line
        .split("items=")
        .nth(1)
        .and_then(|s| s.split(' ').next())
        .expect("the line carries items=");
    let mut printed: i128 = 0;
    for pair in items_field.split(',') {
        let (name, bytes) = pair.split_once(':').expect("name:bytes");
        assert!(!name.is_empty());
        printed += bytes.parse::<i128>().expect("a signed byte count");
    }
    assert_eq!(
        rec.delta_bytes as i128,
        printed + rec.residual_bytes as i128,
        "the printed itemisation must satisfy the printed identity: {line}"
    );

    // Negative 1 (the load-bearing one): drop a required named term *and* absorb its
    // bytes into the residual, exactly as a producer that quietly gives up on a
    // category would. The required-name check has to catch it even though the sum is
    // rebalanced.
    let mut dropped = rec.clone();
    dropped.items.retain(|i| i.name != "kv_device");
    dropped.residual_bytes =
        dropped.delta_bytes - dropped.items.iter().map(|i| i.bytes as i128).sum::<i128>() as i64;
    assert!(
        check_device_mem_reconciliation(&dropped, REQUIRED_ITEMS).is_err(),
        "dropping the named term `kv_device` must be red even when its bytes are absorbed \
         into the residual"
    );

    // Negative 2: inflate a named term by one page; the identity must break.
    let mut inflated = rec.clone();
    for item in &mut inflated.items {
        if item.name == "kv_device" {
            item.bytes += 4096;
        }
    }
    assert!(
        check_device_mem_reconciliation(&inflated, REQUIRED_ITEMS).is_err(),
        "inflating a named term must break delta == sum(items) + residual"
    );

    // Negative 3: a delta that is not the measured free-memory drop.
    let mut lying_delta = rec.clone();
    lying_delta.delta_bytes += 1;
    assert!(
        check_device_mem_reconciliation(&lying_delta, REQUIRED_ITEMS).is_err(),
        "delta_bytes must equal free_before - free_after"
    );

    // Negative 4: a duplicated name double-counts and must be rejected.
    let mut duplicated = rec.clone();
    duplicated.items.push(alloc("rope_tables", 0));
    assert!(check_device_mem_reconciliation(&duplicated, REQUIRED_ITEMS).is_err());

    // Negative 5: the ledger's accounting sum cannot exceed the arena that holds it.
    let mut over = rec.clone();
    over.resident_accounted_bytes = over.resident_arena_bytes() + 1;
    assert!(check_device_mem_reconciliation(&over, REQUIRED_ITEMS).is_err());

    // Negative 6: an anonymous residual is red even when
    // the two-sided identity still balances. This is the 2026-09-27 shape - 5515744 B
    // with a number but no name - and the identity below holds, so the *only* reason
    // this is red is the unnamed residual.
    let mut anonymous = rec.clone();
    anonymous.items.retain(|i| i.name != RUNTIME_OVERHEAD_ITEM);
    anonymous.residual_bytes = OBSERVED_RUNTIME_OVERHEAD as i64;
    assert_eq!(
        anonymous.delta_bytes as i128,
        anonymous.items.iter().map(|i| i.bytes as i128).sum::<i128>()
            + anonymous.residual_bytes as i128,
        "the negative is constructive: the identity balances, only the name is missing"
    );
    assert!(
        check_device_mem_reconciliation(&anonymous, REQUIRED_ITEMS).is_err(),
        "residual_bytes != 0 must be red: every byte of the measured drop needs a name"
    );

    // Positive: the producer names the overhead by *measurement*, and the identity
    // then closes with residual exactly zero. The figure is the measured drop minus
    // the real buffer sizes, not a constant.
    let mut measured = DeviceMemReconciliation::measure(
        NVIDIA_SMI_B200_TOTAL_MIB * MIB,
        190_000_000_000,
        170_000_000_000,
        160_000_000_002,
        190_000_000_000
            - measured_items().iter().map(|i| i.bytes as u64).sum::<u64>()
            - OBSERVED_RUNTIME_OVERHEAD,
        measured_items(),
    );
    measured
        .name_runtime_overhead(RUNTIME_OVERHEAD_ITEM)
        .expect("the measured drop covers the named items");
    assert_eq!(
        measured.item_bytes(RUNTIME_OVERHEAD_ITEM),
        Some(OBSERVED_RUNTIME_OVERHEAD as i64),
        "the overhead term is the measured leftover, itemised"
    );
    assert_eq!(measured.residual_bytes, 0, "the named term closes the identity");
    check_device_mem_reconciliation(&measured, REQUIRED_ITEMS).expect("the named measurement");

    // Negative 7: an item that over-claims the measured drop cannot be papered over
    // by naming a negative overhead; the producer refuses and the gate stays red.
    let mut over_claimed = measured.clone();
    over_claimed.items.retain(|i| i.name != RUNTIME_OVERHEAD_ITEM);
    over_claimed.residual_bytes = 0;
    for item in &mut over_claimed.items {
        if item.name == "kv_device" {
            item.bytes += OBSERVED_RUNTIME_OVERHEAD as i64 + 1;
        }
    }
    assert!(
        over_claimed.name_runtime_overhead(RUNTIME_OVERHEAD_ITEM).is_err(),
        "an over-claiming item set must be refused, not absorbed into the overhead term"
    );
    assert!(
        check_device_mem_reconciliation(&over_claimed, REQUIRED_ITEMS).is_err(),
        "the over-claim must remain red at the gate"
    );

    // Signed items: a released buffer is a negative term and still reconciles.
    let signed_rec = {
        let items = vec![
            alloc("resident_arena", 1_000_000),
            DeviceMemItem::signed("layer_arena", -400_000),
            alloc("kv_device", 0),
            alloc("norm_widen", 0),
            alloc("rope_tables", 0),
            alloc("hidden_row", 0),
            alloc("logits_row", 0),
            alloc("index_carry", 0),
            alloc("pinned_uva_ring", 0),
            alloc(RUNTIME_OVERHEAD_ITEM, 0),
        ];
        let sum: i64 = items.iter().map(|i| i.bytes).sum();
        DeviceMemReconciliation::measure(2_000_000, 1_000_000, 600_000, 600_000, (1_000_000i64 - sum) as u64, items)
    };
    assert_eq!(signed_rec.residual_bytes, 0);
    check_device_mem_reconciliation(&signed_rec, REQUIRED_ITEMS).expect("signed terms reconcile");

    eprintln!(
        "{}",
        marker_ok(format!(
            "delta_bytes={} residual_bytes={} runtime_overhead={} items={} negatives=7 signed=1",
            rec.delta_bytes,
            rec.residual_bytes,
            rec.item_bytes(RUNTIME_OVERHEAD_ITEM).unwrap_or(0),
            rec.items_field()
        ))
    );
}

#[test]
fn p5a1_device_mem_capacity_records_the_a5_reading() {
    // The A5 capacity basis is a measurement, not the nominal constant: the same total the card
    // reports (183359MiB per the k2v5dbg8 nvidia-smi log) must print as exactly the
    // nvidia-smi figure, with the gap to `B200_DEVICE_BYTES` spelled out.
    let smi_bytes = NVIDIA_SMI_B200_TOTAL_MIB * MIB;
    let mut rec = reconciled();
    rec.total_bytes = smi_bytes;
    let line = rec.capacity_line();
    assert!(line.starts_with("hy4-device-mem-capacity detail "));
    assert!(
        line.contains(&format!("measured_total_bytes={smi_bytes}")),
        "the measured total is printed verbatim: {line}"
    );
    assert!(
        line.contains(&format!("measured_total_mib={NVIDIA_SMI_B200_TOTAL_MIB}")),
        "the MiB reading must round-trip the nvidia-smi log: {line}"
    );
    assert!(
        line.contains("delta_vs_nvidia_smi_bytes=0"),
        "a card reporting 183359MiB must match the cited figure exactly: {line}"
    );
    let nominal_gap = smi_bytes as i64 - B200_DEVICE_BYTES as i64;
    assert!(
        line.contains(&format!("delta_vs_nominal_bytes={nominal_gap}")),
        "the nominal-vs-measured gap must be positive and explicit: {line}"
    );
    assert!(
        nominal_gap > 11_000_000_000,
        "the real card is ~11.4 GiB above the decimal 180 GB default: {nominal_gap}"
    );
    eprintln!(
        "{}",
        marker_ok(format!(
            "measured_total_bytes={smi_bytes} delta_vs_nominal_bytes={nominal_gap}"
        ))
    );
}
