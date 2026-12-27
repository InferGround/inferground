//! Fixed record and original TensorRT-LLM Segment ABI for cold DP8 admission.
use crate::{Error, Result};
pub(crate) const H3_BYTES: usize = 6144 * 4;
pub(crate) const HEADER_BYTES: usize = 96;
pub(crate) const RECEIVE_BYTES: usize = 8 * (H3_BYTES + HEADER_BYTES);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Header {
    pub ids: [i32; 8],
    pub weight_bits: [u32; 8],
    pub epoch: u64,
    pub ordinal: u32,
    pub layer: u32,
    pub active: i32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Segment {
    pub src_card: i32,
    pub src_slot: i32,
    pub src_off: u64,
    pub dst_card: i32,
    pub dst_slot: i32,
    pub pad: i32,
    pub align_pad: i32,
    pub dst_off: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Span {pub address: usize, pub bytes: usize, pub card: u8}

#[allow(dead_code)]
pub(crate) struct ColdTables {
    pub pointers: [u64; 32],
    pub h3: [Segment; 64],
    pub headers: [Segment; 64],
}

#[allow(dead_code)]
impl ColdTables {
    pub(crate) fn new(spans: [[Span; 4]; 8], route_rows: usize) -> Result<Self> {
        let fail = |s| Error::new(format!("r4-device-protocol: {s}"));
        if !matches!(route_rows, 8 | 64) {return Err(fail("invalid route frame capacity"));}
        let required = [H3_BYTES + HEADER_BYTES, RECEIVE_BYTES, route_rows * H3_BYTES, 8 * H3_BYTES];
        let mut ranges = Vec::with_capacity(32);
        let mut pointers = [0u64; 32];
        for (card, slots) in spans.iter().enumerate() {
            for (slot, span) in slots.iter().enumerate() {
                let end = span.address.checked_add(span.bytes).ok_or_else(|| fail("buffer extent overflow"))?;
                if span.card as usize != card || span.address == 0 || span.address % 16 != 0 || span.bytes < required[slot] {
                    return Err(fail("fixed record exceeds actual owner buffer span"));
                }
                ranges.push((span.address, end));pointers[card * 4 + slot] = span.address as u64;
            }
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|r| r[0].1 > r[1].0) {return Err(fail("peer buffer spans overlap"));}
        let mut h3 = [Segment::default(); 64];let mut headers = h3;
        for source in 0..8 {
            for expert in 0..8 {
                let index = source * 8 + expert;
                h3[index] = Segment {src_card: source as i32, src_slot: 0, dst_card: expert as i32, dst_slot: 1,
                    dst_off: (source * H3_BYTES) as u64, bytes: H3_BYTES as u64, ..Segment::default()};
                headers[index] = Segment {src_off: H3_BYTES as u64, dst_off: (8 * H3_BYTES + source * HEADER_BYTES) as u64,
                    bytes: HEADER_BYTES as u64, ..h3[index]};
            }
        }
        Ok(Self {pointers, h3, headers})
    }

    pub(crate) fn segment_bytes(segments: &[Segment; 64]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(64 * 48);
        for s in segments {
            bytes.extend(s.src_card.to_le_bytes());bytes.extend(s.src_slot.to_le_bytes());bytes.extend(s.src_off.to_le_bytes());
            bytes.extend(s.dst_card.to_le_bytes());bytes.extend(s.dst_slot.to_le_bytes());bytes.extend(s.pad.to_le_bytes());
            bytes.extend(s.align_pad.to_le_bytes());bytes.extend(s.dst_off.to_le_bytes());bytes.extend(s.bytes.to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cold_admission_distinguishes_native3_c1_from_c8_output_capacity() {
        let spans = |cells| std::array::from_fn(|card| std::array::from_fn(|slot| Span {
            address: 0x100000000 + (card * 4 + slot) * (32 << 20), bytes: cells * H3_BYTES, card: card as u8,
        }));
        assert!(ColdTables::new(spans(24), 8).is_ok());
        assert!(ColdTables::new(spans(24), 64).is_err());
        assert!(ColdTables::new(spans(192), 64).is_ok());
        let mut bad = spans(24);bad[3][1].bytes = 8 * H3_BYTES;
        assert!(ColdTables::new(bad, 8).is_err());
        bad = spans(24);bad[7][2].address = bad[0][2].address;
        assert!(ColdTables::new(bad, 8).is_err());
        bad = spans(24);bad[1][0].card = 0;
        assert!(ColdTables::new(bad, 8).is_err());
    }
    #[test]
    fn rust_record_layout_matches_the_qualified_cuda_abi() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<Header>(), 96);assert_eq!(offset_of!(Header, epoch), 64);assert_eq!(offset_of!(Header, active), 80);
        assert_eq!(size_of::<Segment>(), 48);assert_eq!(offset_of!(Segment, align_pad), 28);assert_eq!(offset_of!(Segment, dst_off), 32);
    }
}
