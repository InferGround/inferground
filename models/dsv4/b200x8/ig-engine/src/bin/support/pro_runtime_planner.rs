//! CPU coordinator for continuous Pro slot scheduling (the planner process).
use super::{R, emit};
use serde_json::json;
use std::io::BufRead;

#[path = "pro_slot_planner.rs"]
mod core;

const _: () = assert!(core::FULL_PREFILL_ROWS == super::full_prefill::PREFILL);

pub(super) fn run(epoch: u64, max_context: usize, prefill_rows: usize, variable: bool) -> R<()> {
    let mtp = std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1");
    let mut planner = core::SlotPlanner::new(epoch, max_context, prefill_rows, variable, mtp)?;
    emit(&json!({"type": "planner_ready", "epoch": epoch}))?;
    for line in std::io::stdin().lock().lines() {
        match planner.handle(serde_json::from_str::<core::Command>(&line?)?)? {
            None => return Ok(()),
            Some(response) => emit(&response)?,
        }
    }
    Ok(())
}
