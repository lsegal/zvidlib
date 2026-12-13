//! The Media Foundation input and output plumbing the AAC and AC-3 decoder
//! MFTs share: one access unit in as a timed sample, and every PCM buffer the
//! transform has ready out.

use std::mem::ManuallyDrop;
use std::ptr;

use windows::Win32::Media::MediaFoundation::{
    IMFSample, IMFTransform, MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE,
    MFCreateMemoryBuffer, MFCreateSample, MFT_OUTPUT_DATA_BUFFER,
};

use crate::aac_encoder::windows_mf::windows_error;
use crate::{Error, ErrorKind, Result};

/// The `codec` access unit `data` as a Media Foundation sample stamped with
/// media sample `position` at `sample_rate`, in 100 ns units.
pub(crate) fn access_unit(
    data: &[u8],
    position: u64,
    sample_rate: u32,
    codec: &str,
) -> Result<IMFSample> {
    let bytes = u32::try_from(data.len()).map_err(|_| {
        Error::new(
            ErrorKind::ResourceLimit,
            format!("{codec} access unit is too large"),
        )
    })?;
    let time = i64::try_from(position).unwrap_or(i64::MAX / 10_000_000) * 10_000_000
        / i64::from(sample_rate.max(1));
    let failed = |action: &str| format!("could not {action} an {codec} buffer");
    unsafe {
        let buffer = MFCreateMemoryBuffer(bytes.max(1))
            .map_err(|error| windows_error(&failed("allocate"), error))?;
        let mut destination = ptr::null_mut();
        buffer
            .Lock(&mut destination, None, None)
            .map_err(|error| windows_error(&failed("lock"), error))?;
        ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len());
        buffer
            .Unlock()
            .map_err(|error| windows_error(&failed("unlock"), error))?;
        buffer
            .SetCurrentLength(bytes)
            .map_err(|error| windows_error(&failed("size"), error))?;
        let sample = MFCreateSample().map_err(|error| {
            windows_error(&format!("could not create an {codec} sample"), error)
        })?;
        sample
            .AddBuffer(&buffer)
            .and_then(|()| sample.SetSampleTime(time))
            .map_err(|error| {
                windows_error(&format!("could not describe an {codec} sample"), error)
            })?;
        Ok(sample)
    }
}

/// Hands every PCM buffer `transform` has ready to `append`, offering it
/// output buffers of `output_size` bytes, and stops when it asks for more
/// input. `decoder` names the transform and `codec` its input in errors.
pub(crate) fn drain_output(
    transform: &IMFTransform,
    output_size: u32,
    decoder: &str,
    codec: &str,
    mut append: impl FnMut(&[u8]),
) -> Result<()> {
    loop {
        unsafe {
            let buffer = MFCreateMemoryBuffer(output_size)
                .map_err(|error| windows_error("could not allocate a PCM buffer", error))?;
            let sample = MFCreateSample()
                .map_err(|error| windows_error("could not create a PCM sample", error))?;
            sample
                .AddBuffer(&buffer)
                .map_err(|error| windows_error("could not create a PCM sample", error))?;
            let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(Some(sample)),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let mut status = 0;
            let result = transform.ProcessOutput(0, &mut buffers, &mut status);
            let sample = ManuallyDrop::take(&mut buffers[0].pSample);
            drop(ManuallyDrop::take(&mut buffers[0].pEvents));
            match result {
                Ok(()) => {}
                Err(error) if error.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
                // The output type is fixed to the track's rate and channel
                // count, so a stream that wants another one is not the
                // stream the track described.
                Err(error) if error.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    return Err(Error::new(
                        ErrorKind::Codec,
                        format!("{decoder} decoder output format changed unexpectedly"),
                    ));
                }
                Err(error) => {
                    return Err(Error::new(
                        ErrorKind::Codec,
                        format!("malformed {codec} access unit: {error}"),
                    ));
                }
            }
            let Some(sample) = sample else { continue };
            let buffer = sample
                .ConvertToContiguousBuffer()
                .map_err(|error| windows_error("could not read a PCM sample", error))?;
            let mut data = ptr::null_mut();
            let mut length = 0;
            buffer
                .Lock(&mut data, None, Some(&mut length))
                .map_err(|error| windows_error("could not lock a PCM buffer", error))?;
            append(std::slice::from_raw_parts(
                data.cast_const(),
                length as usize,
            ));
            buffer
                .Unlock()
                .map_err(|error| windows_error("could not unlock a PCM buffer", error))?;
        }
    }
}
