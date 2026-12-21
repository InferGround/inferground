//! The block-table bookkeeping shared by the host twin (`KvHost`) and the device
//! arena (`KvDevice`). One implementation, two users -- so these tests are what keeps the
//! host and device paths from drifting apart before G-W6-9 compares their bytes.

use mimo26f_kernels::kv_dev::KvTables;

fn tables() -> KvTables {
    // 4 physical blocks, at most 4 per request, 128 tokens per block
    KvTables::new(4, 4, 128).expect("tables")
}

#[test]
fn requests_resolve_through_their_own_table() {
    let mut t = tables();
    let r0 = t.attach(&[3, 1, 0, 2]).expect("attach r0");
    let r1 = t.attach(&[0, 2, 3, 1]).expect("attach r1");
    assert_eq!((r0, r1), (0, 1));
    assert_eq!(t.attached(), 2);
    // each request keeps its own mapping
    assert_eq!(t.physical(r0, 0).unwrap(), 3);
    assert_eq!(t.physical(r0, 128).unwrap(), 1);
    assert_eq!(t.physical(r0, 384).unwrap(), 2);
    assert_eq!(t.physical(r1, 384).unwrap(), 1);
    // the last block holds its last token
    assert_eq!(t.physical(r0, 511).unwrap(), 2);
    // a detached request stops resolving and hands its blocks back
    assert_eq!(t.detach(r0).unwrap(), vec![3, 1, 0, 2]);
    assert_eq!(t.attached(), 1);
    assert!(t.physical(r0, 0).is_err());
    assert!(t.table(r0).unwrap().is_empty());
}

#[test]
fn the_guards_are_the_same_ones_the_host_twin_uses() {
    let mut t = tables();
    // a request must own at least one block, and at most table_stride
    assert!(t.attach(&[]).is_err());
    assert!(t.attach(&[0, 1, 2, 3, 0]).is_err(), "longer than table_stride");
    // a block must be live, and a request may not map one twice
    assert!(t.attach(&[0, 1, 2, 4]).is_err());
    assert!(t.attach(&[0, 1, 1, 2]).is_err());
    // a shorter table is legal as long as the positions used are covered
    let r = t.attach(&[2, 3]).expect("a two-block request");
    assert_eq!(t.physical(r, 127).unwrap(), 2);
    assert_eq!(t.physical(r, 128).unwrap(), 3);
    assert!(t.physical(r, 256).is_err(), "the third logical block is missing");
    // an unattached request has no mapping at all
    assert!(t.physical(9, 0).is_err());
    assert!(t.detach(9).is_err());
}

#[test]
fn spill_lists_resolve_logical_blocks_once() {
    let mut t = tables();
    let r = t.attach(&[3, 1, 0, 2]).expect("attach");
    assert_eq!(t.spill_list(r, &[0, 2]).unwrap(), vec![3, 0]);
    assert_eq!(t.spill_list(r, &[3]).unwrap(), vec![2]);
    assert!(t.spill_list(r, &[0, 0]).is_err(), "duplicate logical block");
    assert!(t.spill_list(r, &[4]).is_err(), "logical block not mapped");
    assert!(t.spill_list(7, &[0]).is_err(), "request not attached");
}

#[test]
fn zero_sized_geometries_are_refused() {
    assert!(KvTables::new(0, 4, 128).is_err());
    assert!(KvTables::new(4, 0, 128).is_err());
    assert!(KvTables::new(4, 4, 0).is_err());
}

/// The request-slot finding, at the layer the change lives in: the request id is a
/// table row, `detach` makes its row the next reuse candidate, and with every row taken
/// `attach` refuses instead of handing out a row the device table cannot address.
#[test]
fn a_detached_row_is_reused_before_a_new_one_is_pushed() {
    let mut t = tables();
    assert_eq!(t.attach(&[0, 1, 2, 3]).unwrap(), 0);
    assert_eq!(t.attach(&[1, 0, 3, 2]).unwrap(), 1);
    assert_eq!(t.attach(&[2, 3, 0, 1]).unwrap(), 2);
    assert_eq!(t.attach(&[3, 2, 1, 0]).unwrap(), 3);
    // Every one of the four rows is taken: row 4 does not exist for the device table.
    let full = t.attach(&[0, 1, 2, 3]).expect_err("no request row is left");
    assert!(
        full.to_string()
            .contains("kv: no request row left in the block table"),
        "unexpected refusal: {full}"
    );
    // Reuse is smallest-row-first and the reused row resolves through its new table.
    assert_eq!(t.detach(1).unwrap(), vec![1, 0, 3, 2]);
    assert_eq!(t.detach(2).unwrap(), vec![2, 3, 0, 1]);
    assert_eq!(t.attach(&[2, 3, 0, 1]).unwrap(), 1);
    assert_eq!(t.physical(1, 0).unwrap(), 2);
    // The pool's entry registers at the pool's slot and refuses a row that is not free.
    assert!(t.attach_owned(2, &[2, 3, 0, 1]).unwrap() == 2);
    let busy = t.attach_owned(2, &[0, 1, 2, 3]).expect_err("row 2 is busy");
    assert!(
        busy.to_string()
            .contains("kv: the request row is not free (detach before attach_owned)"),
        "unexpected refusal: {busy}"
    );
    let oob = t.attach_owned(4, &[0, 1, 2, 3]).expect_err("row 4 has no window");
    assert!(
        oob.to_string().contains("kv: request out of table range"),
        "unexpected refusal: {oob}"
    );
    eprintln!(
        "w6-kv-tables OK detail=detached_rows_reused_smallest_first no_row_left=Err busy_row=Err"
    );
}
