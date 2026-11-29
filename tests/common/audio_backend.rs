//! An `AudioOutputBackend` the on-demand playback tests drive by hand: its
//! clock is whatever the test sets, and it keeps every buffer scheduled on it.

use std::sync::{Arc, Mutex};

use zvidlib::{AudioBuffer, AudioOutputBackend, Result};

#[derive(Clone, Default)]
pub struct Backend {
    pub clock: Arc<Mutex<u64>>,
    pub scheduled: Arc<Mutex<Vec<AudioBuffer>>>,
}

impl AudioOutputBackend for Backend {
    fn clock_samples(&self) -> u64 {
        *self.clock.lock().unwrap()
    }
    fn start(&mut self, _: u64) -> Result<()> {
        Ok(())
    }
    fn schedule(&mut self, buffer: AudioBuffer, _: u64) -> Result<()> {
        self.scheduled.lock().unwrap().push(buffer);
        Ok(())
    }
    fn cancel_queued(&mut self, _: u64) -> Result<()> {
        Ok(())
    }
    fn stop(&mut self) -> Result<()> {
        Ok(())
    }
}
