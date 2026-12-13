//! D8 output serialization (slice P4.2-c6): dependency-free container writers plus
//! the mux command line.
//!
//! Ported from the vendored upstream `minimax_h3_wav.cpp` and `minimax_h3_mux.cpp`.
//! The module writes ARTIFACTS and BUILDS the ffmpeg argv; it never spawns a
//! process, because the process boundary is a ratified library decision
//! (`minimax_h3_mux.cpp:11-19`).

pub mod mux;
pub mod wav;

pub use mux::{build_mp4_mux_args, write_ppm_frame, MuxRequest, VideoFrameShape};
pub use wav::{read_wav, write_wav, WavRead, WAV_HEADER_BYTES};
