//! `ig-pro-serve`'s module tree: the batcher, the worker group and planner link, the
//! slot planner, the wire constants and the HTTP front end.

#[path = "../bin/support/pro_serve_batcher.rs"]
pub mod batcher;
#[path = "../bin/support/pro_cpu_pin.rs"]
pub mod cpu_pin;
#[path = "../bin/support/pro_serve_http.rs"]
pub mod http;
#[path = "../bin/support/pro_slot_planner.rs"]
pub mod slot_planner;
#[path = "../bin/support/pro_spin_lines.rs"]
pub mod spin_lines;
#[path = "../bin/support/pro_serve_wire.rs"]
pub mod wire;
#[path = "../bin/support/pro_serve_workers.rs"]
pub mod workers;
