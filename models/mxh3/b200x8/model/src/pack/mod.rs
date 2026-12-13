//! Packed-sequence building blocks (H3 Phase 3, slice D1).
//!
//! Slice P3.2-c lands the fp64 position-grid primitives in [`grid`]. Slice
//! P4.2-c1 adds the latent/pack math ([`latent`]), the eta = 0 scheduler
//! ([`sched`]), the condition-noise augmentation ([`cond_noise`]) and the
//! presentation token tags ([`presentation`]). Slice P4.2-c8 adds the fl2va /
//! ref2va builders ([`sequence`]), so the five `l1.packed_sequence.*` cases are
//! now produced by this crate rather than by the host twin.

pub mod cond_noise;
pub mod grid;
pub mod latent;
pub mod presentation;
pub mod sched;
pub mod sequence;
