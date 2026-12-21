//! SGLang-style early shared-input dependency with a single-consumer event ticket.
use crate::{Error, Result};
use std::cell::Cell;

pub(crate) const SWITCH: &str = "IG_MIMO26F_R7_SHARED_EARLY_FORK";

#[derive(Default)]
pub(crate) struct Ticket(Cell<bool>);
impl Ticket {
    pub(crate) fn prepare(&self) -> Result<()> {
        if self.0.replace(true) {
            Err(Error::new("early shared-input dependency is already pending"))
        } else {
            Ok(())
        }
    }
    pub(crate) fn consume(&self) -> Result<()> {
        if self.0.replace(false) {
            Ok(())
        } else {
            Err(Error::new(
                "early shared launch has no prepared input dependency",
            ))
        }
    }
    pub(crate) fn cancel(&self) -> bool {
        self.0.replace(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_branch_consumes_one_input_ticket_and_errors_can_retire_it() {
        let state = Ticket::default();
        assert!(state.consume().is_err());
        assert!(!state.cancel());
        state.prepare().unwrap();
        assert!(state.prepare().is_err());
        state.consume().unwrap();
        assert!(state.consume().is_err());
        state.prepare().unwrap();
        assert!(state.cancel());
        assert!(!state.cancel());
        assert!(state.consume().is_err());
        state.prepare().unwrap();
        state.consume().unwrap();
    }
}
