//! The worker thread that owns a platform decoder's hardware session, and the handle that sends
//! it requests, shared by the NVDEC and Media Foundation backends.

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use crate::engine::hvcc::HvccRecord;
use crate::{
    AvcConfigurationRecord, CancellationToken, DecodedVideoFrame, EncodedVideoSample, Error,
    ErrorKind, Result, VideoDecoder, avc, hevc_annexb,
};

type Response = SyncSender<Result<Vec<DecodedVideoFrame>>>;

enum Command {
    Submit {
        sample: EncodedVideoSample,
        cancellation: CancellationToken,
        response: Response,
    },
    Drain {
        cancellation: CancellationToken,
        response: Response,
    },
    Reset {
        response: Response,
    },
    SetOutputWanted {
        wanted: bool,
        response: Response,
    },
    Stop,
}

/// The decoder a worker thread owns, created on and never leaving that thread.
pub(crate) trait WorkerCore {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>>;
    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>>;
    fn reset(&mut self) -> Result<()>;
    fn set_output_wanted(&mut self, wanted: bool);
}

/// How a backend's worker names itself in its errors.
pub(crate) struct WorkerNames {
    /// The OS thread's name.
    pub thread: String,
    /// The worker, in errors starting it, such as "NVDEC worker".
    pub startup: &'static str,
    /// The worker, in errors sending it requests.
    pub requests: &'static str,
}

/// A [`VideoDecoder`] whose every call is a request to the worker thread that owns its
/// [`WorkerCore`].
pub(crate) struct WorkerDecoder {
    commands: SyncSender<Command>,
    worker: Option<JoinHandle<()>>,
    requests: &'static str,
}

impl WorkerDecoder {
    /// Starts the worker, which creates its core with `create`, and waits until it has.
    pub(crate) fn spawn<C: WorkerCore>(
        names: WorkerNames,
        create: impl FnOnce() -> Result<C> + Send + 'static,
    ) -> Result<Box<dyn VideoDecoder>> {
        let WorkerNames {
            thread,
            startup,
            requests,
        } = names;
        let (command_tx, command_rx) = sync_channel(1);
        let (ready_tx, ready_rx) = sync_channel(1);
        let worker = thread::Builder::new()
            .name(thread)
            .spawn(move || match create() {
                Ok(core) => {
                    if ready_tx.send(Ok(())).is_ok() {
                        run_worker(core, command_rx);
                    }
                }
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                }
            })
            .map_err(|error| codec(format!("could not start {startup}: {error}")))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Box::new(Self {
                commands: command_tx,
                worker: Some(worker),
                requests,
            })),
            Ok(Err(error)) => {
                let _ = worker.join();
                Err(error)
            }
            Err(_) => {
                let _ = worker.join();
                Err(codec(format!("{startup} stopped during initialization")))
            }
        }
    }

    fn request(&self, make: impl FnOnce(Response) -> Command) -> Result<Vec<DecodedVideoFrame>> {
        let (response_tx, response_rx) = sync_channel(1);
        self.commands
            .send(make(response_tx))
            .map_err(|_| codec(format!("{} is not running", self.requests)))?;
        response_rx
            .recv()
            .map_err(|_| codec(format!("{} stopped unexpectedly", self.requests)))?
    }
}

impl VideoDecoder for WorkerDecoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        self.request(|response| Command::Submit {
            sample: sample.clone(),
            cancellation: cancellation.clone(),
            response,
        })
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        self.request(|response| Command::Drain {
            cancellation: cancellation.clone(),
            response,
        })
    }

    fn reset(&mut self) -> Result<()> {
        self.request(|response| Command::Reset { response })
            .map(|_| ())
    }

    /// Forwards the hint to the worker and waits for it, so that a sample submitted after this
    /// returns is decoded under the setting the caller asked for. The command channel is FIFO,
    /// so the wait is not what orders it; it is what keeps a dropped worker visible here rather
    /// than silently leaving the decoder converting frames nobody wants.
    fn set_output_wanted(&mut self, wanted: bool) {
        let _ = self.request(|response| Command::SetOutputWanted { wanted, response });
    }
}

impl Drop for WorkerDecoder {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run_worker(mut core: impl WorkerCore, commands: Receiver<Command>) {
    while let Ok(command) = commands.recv() {
        match command {
            Command::Submit {
                sample,
                cancellation,
                response,
            } => {
                let _ = response.send(core.submit(&sample, &cancellation));
            }
            Command::Drain {
                cancellation,
                response,
            } => {
                let _ = response.send(core.drain(&cancellation));
            }
            Command::Reset { response } => {
                let _ = response.send(core.reset().map(|()| Vec::new()));
            }
            Command::SetOutputWanted { wanted, response } => {
                core.set_output_wanted(wanted);
                let _ = response.send(Ok(Vec::new()));
            }
            Command::Stop => return,
        }
    }
}

/// Whether `check` succeeds on a fresh thread named `name`, which is where a backend probes the
/// host so that the session it opens never touches the caller's thread.
pub(crate) fn probe_on_thread(
    name: &str,
    check: impl FnOnce() -> Result<()> + Send + 'static,
) -> bool {
    let (ready_tx, ready_rx) = sync_channel(1);
    if thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let _ = ready_tx.send(check());
        })
        .is_err()
    {
        return false;
    }
    matches!(ready_rx.recv(), Ok(Ok(())))
}

/// Length-prefixed H.264 or HEVC access units, rewritten to Annex B with the parameter sets
/// ahead of every random-access sample.
pub(crate) struct LengthPrefixed {
    nal_length_size: usize,
    parameter_sets: Vec<u8>,
}

impl LengthPrefixed {
    pub(crate) fn h264(record: &AvcConfigurationRecord) -> Self {
        Self {
            nal_length_size: record.length_size,
            parameter_sets: avc::annex_b_parameter_sets(record),
        }
    }

    pub(crate) fn hevc(record: &HvccRecord) -> Self {
        Self {
            nal_length_size: record.length_size,
            parameter_sets: hevc_annexb::annex_b_parameter_sets(record),
        }
    }

    /// `sample` as Annex B H.264.
    pub(crate) fn h264_sample(
        &self,
        sample: &EncodedVideoSample,
        max_allocation_bytes: u64,
    ) -> Result<Vec<u8>> {
        avc::annex_b_sample(
            sample,
            self.nal_length_size,
            &self.parameter_sets,
            max_allocation_bytes,
        )
    }

    /// `sample` as Annex B HEVC.
    pub(crate) fn hevc_sample(
        &self,
        sample: &EncodedVideoSample,
        max_allocation_bytes: u64,
    ) -> Result<Vec<u8>> {
        hevc_annexb::annex_b_sample(
            sample,
            self.nal_length_size,
            &self.parameter_sets,
            max_allocation_bytes,
        )
    }
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}
