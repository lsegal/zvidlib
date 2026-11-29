//! The request a platform decoder handle sends to the worker thread that owns the hardware
//! session, shared by the NVDEC and Media Foundation backends.

use std::sync::mpsc::SyncSender;

use crate::{CancellationToken, DecodedVideoFrame, EncodedVideoSample, Result};

pub(crate) enum Command {
    Submit {
        sample: EncodedVideoSample,
        cancellation: CancellationToken,
        response: SyncSender<Result<Vec<DecodedVideoFrame>>>,
    },
    Drain {
        cancellation: CancellationToken,
        response: SyncSender<Result<Vec<DecodedVideoFrame>>>,
    },
    Reset {
        response: SyncSender<Result<Vec<DecodedVideoFrame>>>,
    },
    SetOutputWanted {
        wanted: bool,
        response: SyncSender<Result<Vec<DecodedVideoFrame>>>,
    },
    Stop,
}
