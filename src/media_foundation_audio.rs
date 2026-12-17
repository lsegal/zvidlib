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
    let bytes = access_unit_length(data.len(), codec)?;
    let time = i64::try_from(position).unwrap_or(i64::MAX / 10_000_000) * 10_000_000
        / i64::from(sample_rate.max(1));
    unsafe {
        let buffer = MFCreateMemoryBuffer(bytes.max(1)).map_err(buffer_error("allocate", codec))?;
        let mut destination = ptr::null_mut();
        buffer
            .Lock(&mut destination, None, None)
            .map_err(buffer_error("lock", codec))?;
        ptr::copy_nonoverlapping(data.as_ptr(), destination, data.len());
        buffer.Unlock().map_err(buffer_error("unlock", codec))?;
        buffer
            .SetCurrentLength(bytes)
            .map_err(buffer_error("size", codec))?;
        let sample = MFCreateSample().map_err(sample_error("create", codec))?;
        sample
            .AddBuffer(&buffer)
            .and_then(|()| sample.SetSampleTime(time))
            .map_err(sample_error("describe", codec))?;
        Ok(sample)
    }
}

/// The byte length of a `codec` access unit of `length` bytes as Media
/// Foundation counts it, which is at most `u32::MAX`.
fn access_unit_length(length: usize, codec: &str) -> Result<u32> {
    u32::try_from(length).map_err(|_| {
        Error::new(
            ErrorKind::ResourceLimit,
            format!("{codec} access unit is too large"),
        )
    })
}

/// The one call [`drain_output`] makes on a transform: `IMFTransform`'s
/// `ProcessOutput` for a single output stream, which the tests stand in for.
pub(crate) trait OutputTransform {
    /// Offers `buffers` to the transform to fill.
    ///
    /// # Safety
    ///
    /// Each buffer's sample must be one the transform may write to or replace.
    unsafe fn process_output(
        &self,
        buffers: &mut [MFT_OUTPUT_DATA_BUFFER],
    ) -> windows::core::Result<()>;
}

impl OutputTransform for IMFTransform {
    unsafe fn process_output(
        &self,
        buffers: &mut [MFT_OUTPUT_DATA_BUFFER],
    ) -> windows::core::Result<()> {
        let mut status = 0;
        unsafe { self.ProcessOutput(0, buffers, &mut status) }
    }
}

/// Hands every PCM buffer `transform` has ready to `append`, offering it
/// output buffers of `output_size` bytes, and stops when it asks for more
/// input. `decoder` names the transform and `codec` its input in errors.
pub(crate) fn drain_output(
    transform: &impl OutputTransform,
    output_size: u32,
    decoder: &str,
    codec: &str,
    mut append: impl FnMut(&[u8]),
) -> Result<()> {
    loop {
        unsafe {
            let buffer = MFCreateMemoryBuffer(output_size)
                .map_err(failure("could not allocate a PCM buffer"))?;
            let sample = MFCreateSample().map_err(failure("could not create a PCM sample"))?;
            sample
                .AddBuffer(&buffer)
                .map_err(failure("could not create a PCM sample"))?;
            let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: 0,
                pSample: ManuallyDrop::new(Some(sample)),
                dwStatus: 0,
                pEvents: ManuallyDrop::new(None),
            }];
            let result = transform.process_output(&mut buffers);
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
                .map_err(failure("could not read a PCM sample"))?;
            let mut data = ptr::null_mut();
            let mut length = 0;
            buffer
                .Lock(&mut data, None, Some(&mut length))
                .map_err(failure("could not lock a PCM buffer"))?;
            append(std::slice::from_raw_parts(
                data.cast_const(),
                length as usize,
            ));
            buffer
                .Unlock()
                .map_err(failure("could not unlock a PCM buffer"))?;
        }
    }
}

/// Maps a failed Media Foundation call to a codec error that says what
/// `context` was being attempted. Only the system's own allocators, buffers
/// and MFT registry fail these calls, so one mapping serves them all.
pub(crate) fn failure(context: &str) -> impl FnOnce(windows::core::Error) -> Error + '_ {
    move |error| windows_error(context, error)
}

/// [`failure`] for the step `action` on a `codec` input buffer.
fn buffer_error<'a>(
    action: &'a str,
    codec: &'a str,
) -> impl FnOnce(windows::core::Error) -> Error + 'a {
    move |error| windows_error(&format!("could not {action} an {codec} buffer"), error)
}

/// [`failure`] for the step `action` on a `codec` input sample.
fn sample_error<'a>(
    action: &'a str,
    codec: &'a str,
) -> impl FnOnce(windows::core::Error) -> Error + 'a {
    move |error| windows_error(&format!("could not {action} an {codec} sample"), error)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;

    use windows::Win32::Foundation::E_FAIL;
    use windows::core::HRESULT;

    use super::*;
    use crate::aac_encoder::windows_mf::ensure_media_foundation;

    /// What one `ProcessOutput` call of a [`FakeTransform`] does.
    enum Output {
        /// Writes these PCM bytes into the offered sample.
        Pcm(&'static [u8]),
        /// Releases the offered sample and reports success with none.
        NoSample,
        /// Fails with this result.
        Fail(HRESULT),
    }

    /// A transform that plays back a script of `ProcessOutput` results, then
    /// asks for more input.
    struct FakeTransform {
        outputs: RefCell<VecDeque<Output>>,
    }

    impl OutputTransform for FakeTransform {
        unsafe fn process_output(
            &self,
            buffers: &mut [MFT_OUTPUT_DATA_BUFFER],
        ) -> windows::core::Result<()> {
            let output = &mut buffers[0];
            match self.outputs.borrow_mut().pop_front() {
                None => Err(MF_E_TRANSFORM_NEED_MORE_INPUT.into()),
                Some(Output::Fail(code)) => Err(code.into()),
                Some(Output::NoSample) => {
                    unsafe { drop(ManuallyDrop::take(&mut output.pSample)) };
                    output.pSample = ManuallyDrop::new(None);
                    Ok(())
                }
                Some(Output::Pcm(pcm)) => unsafe {
                    let buffer = output.pSample.as_ref().unwrap().GetBufferByIndex(0)?;
                    let mut data = ptr::null_mut();
                    buffer.Lock(&mut data, None, None)?;
                    ptr::copy_nonoverlapping(pcm.as_ptr(), data, pcm.len());
                    buffer.Unlock()?;
                    buffer.SetCurrentLength(pcm.len() as u32)
                },
            }
        }
    }

    fn transform(outputs: impl IntoIterator<Item = Output>) -> FakeTransform {
        ensure_media_foundation().unwrap();
        FakeTransform {
            outputs: RefCell::new(outputs.into_iter().collect()),
        }
    }

    fn drain(transform: &FakeTransform, decoder: &str, codec: &str) -> Result<Vec<u8>> {
        let mut pcm = Vec::new();
        drain_output(transform, 64, decoder, codec, |bytes| {
            pcm.extend_from_slice(bytes);
        })?;
        Ok(pcm)
    }

    #[test]
    fn access_unit_carries_the_bytes_and_the_position_in_100_ns_units() {
        ensure_media_foundation().unwrap();
        let sample = access_unit(&[1, 2, 3, 4], 72_000, 48_000, "AAC").unwrap();
        unsafe {
            assert_eq!(sample.GetSampleTime().unwrap(), 15_000_000);
            let buffer = sample.ConvertToContiguousBuffer().unwrap();
            let mut data = ptr::null_mut();
            let mut length = 0;
            buffer.Lock(&mut data, None, Some(&mut length)).unwrap();
            assert_eq!(
                std::slice::from_raw_parts(data, length as usize),
                [1, 2, 3, 4]
            );
            buffer.Unlock().unwrap();
        }
    }

    #[test]
    fn an_empty_access_unit_is_an_empty_sample() {
        ensure_media_foundation().unwrap();
        let sample = access_unit(&[], 0, 0, "AC-3").unwrap();
        unsafe {
            assert_eq!(sample.GetSampleTime().unwrap(), 0);
            assert_eq!(sample.GetTotalLength().unwrap(), 0);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn an_access_unit_past_u32_max_bytes_is_a_resource_limit() {
        assert_eq!(access_unit_length(4096, "AAC").unwrap(), 4096);
        let error = access_unit_length(usize::MAX, "AC-3").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResourceLimit);
        assert!(error.to_string().contains("AC-3 access unit is too large"));
    }

    #[test]
    fn failed_calls_name_the_step_and_the_codec() {
        let cases = [
            (
                failure("could not lock a PCM buffer")(E_FAIL.into()),
                "could not lock a PCM buffer",
            ),
            (
                buffer_error("unlock", "AAC")(E_FAIL.into()),
                "could not unlock an AAC buffer",
            ),
            (
                sample_error("describe", "AC-3")(E_FAIL.into()),
                "could not describe an AC-3 sample",
            ),
        ];
        for (error, context) in cases {
            assert_eq!(error.kind(), ErrorKind::Codec);
            assert!(error.to_string().contains(context), "{error}");
        }
    }

    #[test]
    fn drain_appends_every_ready_buffer_until_the_transform_wants_input() {
        let transform = transform([
            Output::Pcm(&[1, 2, 3, 4]),
            Output::NoSample,
            Output::Pcm(&[5, 6]),
        ]);
        assert_eq!(drain(&transform, "AAC", "AAC").unwrap(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(drain(&transform, "AAC", "AAC").unwrap(), []);
    }

    #[test]
    fn a_stream_change_is_a_codec_error_naming_the_decoder() {
        let transform = transform([
            Output::Pcm(&[1, 2]),
            Output::Fail(MF_E_TRANSFORM_STREAM_CHANGE),
        ]);
        let error = drain(&transform, "AC-3", "E-AC-3").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(
            error
                .to_string()
                .contains("AC-3 decoder output format changed unexpectedly"),
            "{error}"
        );
    }

    #[test]
    fn any_other_output_failure_is_a_malformed_access_unit() {
        let transform = transform([Output::Fail(E_FAIL)]);
        let error = drain(&transform, "AAC", "AAC").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Codec);
        assert!(
            error.to_string().contains("malformed AAC access unit"),
            "{error}"
        );
    }
}
