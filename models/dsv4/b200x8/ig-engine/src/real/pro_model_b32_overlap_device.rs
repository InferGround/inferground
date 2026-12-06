//! Device result snapshots for overlap. The forward never waits on the copy stream.
use super::b32_graph::B32OverlapWait;
use super::{DeviceBuf, ProOperatorOwner, Result, allocate};
use crate::pro_schedule::StepId;
use ig_kernels::{CopySeg, SideStream, XEvent};
use std::time::Instant;

struct ReadbackBank {
    segments: DeviceBuf,
    device: DeviceBuf,
    host: DeviceBuf,
    produced: Option<XEvent>,
    delivered: Option<XEvent>,
    step: Option<StepId>,
}

impl ReadbackBank {
    fn new(
        owner: &ProOperatorOwner,
        ranges: &[(*const u8, usize, usize)],
        size: usize,
    ) -> Result<Self> {
        let descriptor_bytes = ranges.len() * std::mem::size_of::<CopySeg>();
        owner.budget((size + descriptor_bytes) as u64)?;
        let mut device = allocate(owner, size)?;
        let copies: Vec<_> = ranges
            .iter()
            .map(|&(src, offset, bytes)| CopySeg {
                src,
                dst: device.ptr_mut_at(offset).cast::<u8>(),
                bytes,
            })
            .collect();
        let mut segments = allocate(owner, descriptor_bytes)?;
        segments.write(0, ig_kernels::as_bytes(&copies))?;
        let mut bank = Self {
            segments,
            device,
            host: DeviceBuf::alloc_pinned(size)?,
            produced: None,
            delivered: None,
            step: None,
        };
        bank.produced = Some(XEvent::new()?);
        bank.delivered = Some(XEvent::new()?);
        Ok(bank)
    }
}

impl Drop for ReadbackBank {
    fn drop(&mut self) {
        for event in [self.produced.take(), self.delivered.take()]
            .into_iter()
            .flatten()
        {
            let _ = event.destroy();
        }
    }
}

/// Result snapshots outlive both streams. The oldest slot cannot be recycled
/// before its verified result has been consumed.
pub(super) struct B32OverlapReadback {
    owner: ProOperatorOwner,
    count: usize,
    banks: [ReadbackBank; 2],
    copy_stream: SideStream,
    staging: Option<XEvent>,
}

impl B32OverlapReadback {
    pub(super) fn new(
        owner: &ProOperatorOwner,
        ranges: &[(*const u8, usize, usize)],
        size: usize,
    ) -> Result<Self> {
        owner.check()?;
        let banks = [
            ReadbackBank::new(owner, ranges, size)?,
            ReadbackBank::new(owner, ranges, size)?,
        ];
        let copy_stream = SideStream::new()?;
        Ok(Self {
            owner: owner.child(),
            count: ranges.len(),
            banks,
            copy_stream,
            staging: Some(XEvent::new()?),
        })
    }

    /// Record only host staging, before its forward, so the next CPU
    /// preparation can safely refill the pinned operands during that forward.
    pub(super) fn record_staging(&self, origin: &SideStream) -> Result<()> {
        self.staging
            .as_ref()
            .expect("B32 staging event")
            .record_on(origin)?;
        Ok(())
    }

    pub(super) fn wait_staging(&self) -> Result<()> {
        self.staging.as_ref().expect("B32 staging event").sync()?;
        Ok(())
    }

    /// # Safety
    /// Producers have joined the origin stream. Every raw source remains
    /// bound until both streams are drained.
    pub(super) unsafe fn enqueue(&mut self, step: StepId, origin: &SideStream) -> Result<()> {
        self.owner.check()?;
        origin.require_outside_capture()?;
        if self.banks.iter().filter_map(|bank| bank.step).any(|prior| {
            prior.epoch != step.epoch || prior.ordinal.checked_add(1) != Some(step.ordinal)
        }) {
            return Err("Pro overlap producer is not the immediate successor".into());
        }
        let bank = self
            .banks
            .iter_mut()
            .find(|bank| bank.step.is_none())
            .ok_or("Pro overlap readback already has two live snapshots")?;
        let queued = (|| -> Result<()> {
            unsafe { ig_kernels::copy_segments_on(&bank.segments, self.count, origin)? };
            let produced = bank.produced.as_ref().expect("B32 forward event");
            produced.record_on(origin)?;
            produced.wait_on(&self.copy_stream)?;
            unsafe {
                ig_kernels::d2h_async_on(
                    &bank.host,
                    0,
                    &bank.device,
                    0,
                    bank.device.bytes(),
                    &self.copy_stream,
                )?
            };
            bank.delivered
                .as_ref()
                .expect("B32 result event")
                .record_on(&self.copy_stream)?;
            Ok(())
        })();
        if let Err(error) = queued {
            if origin.synchronize().is_err() || self.copy_stream.synchronize().is_err() {
                std::process::abort();
            }
            return Err(error);
        }
        bank.step = Some(step);
        Ok(())
    }

    pub(super) fn finish<T>(
        &mut self,
        expected: StepId,
        verify: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<(T, Option<B32OverlapWait>)> {
        self.owner.check()?;
        let (bank, step) = self
            .banks
            .iter_mut()
            .filter_map(|bank| bank.step.map(|step| (bank, step)))
            .min_by_key(|(_, step)| step.ordinal)
            .ok_or("Pro overlap result is absent")?;
        if step != expected {
            return Err("Pro overlap result must drain in producer order".into());
        }
        let delivered = bank.delivered.as_ref().expect("B32 result event");
        // Match the live progress step cadence, and measure only the event
        // synchronization call, excluding CPU validation and the ready query.
        let probe = if expected.ordinal.is_multiple_of(16) {
            Some((delivered.query_ready()?, Instant::now()))
        } else {
            None
        };
        delivered.sync()?;
        let receipt = probe.map(|(ready, start)| -> Result<B32OverlapWait> {
            Ok(B32OverlapWait {
                step: expected,
                copy_event_ready_at_host_wait: ready,
                host_sync_ns: u64::try_from(start.elapsed().as_nanos())?,
            })
        }).transpose()?;
        let value = verify(
            bank.host
                .host_bytes(bank.device.bytes())
                .ok_or("Pro overlap pinned result is absent")?,
        )?;
        bank.step = None;
        Ok((value, receipt))
    }
}

impl Drop for B32OverlapReadback {
    fn drop(&mut self) {
        if self.banks.iter().any(|bank| bank.step.is_some())
            && self.copy_stream.synchronize().is_err()
        {
            std::process::abort();
        }
        if let Some(event) = self.staging.take() {
            let _ = event.destroy();
        }
    }
}
