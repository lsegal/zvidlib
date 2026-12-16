//! Default-device PCM output for native targets.

use crate::{AudioBuffer, AudioOutputBackend, Error, ErrorKind, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig, SupportedStreamConfigRange};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct QueuedPcm {
    samples: Vec<f32>,
    cursor: usize,
}

struct OutputState {
    queued: VecDeque<QueuedPcm>,
    generation: u64,
}

/// The device side of [`DefaultAudioOutput`]: the configurations an output
/// device offers and the stream it opens.
///
/// `cpal::Device` is the only implementation outside tests; the seam lets
/// the format negotiation, stream setup, and error reporting run without
/// audio hardware.
trait OutputDevice {
    fn output_configs(&self) -> std::result::Result<Vec<SupportedStreamConfigRange>, String>;

    /// Opens a paused stream that calls `fill` for each device buffer and
    /// `fail` when the stream reports an error.
    fn open_stream<T: SizedSample + FromSample<f32>>(
        &self,
        config: &StreamConfig,
        fill: impl FnMut(&mut [T]) + Send + 'static,
        fail: impl FnMut(String) + Send + 'static,
    ) -> std::result::Result<Box<dyn OutputStream>, String>;
}

/// A device stream [`DefaultAudioOutput`] starts and stops.
trait OutputStream {
    fn play(&self) -> std::result::Result<(), String>;
    fn pause(&self) -> std::result::Result<(), String>;
}

impl OutputDevice for cpal::Device {
    fn output_configs(&self) -> std::result::Result<Vec<SupportedStreamConfigRange>, String> {
        Ok(self
            .supported_output_configs()
            .map_err(|e| e.to_string())?
            .collect())
    }

    fn open_stream<T: SizedSample + FromSample<f32>>(
        &self,
        config: &StreamConfig,
        mut fill: impl FnMut(&mut [T]) + Send + 'static,
        mut fail: impl FnMut(String) + Send + 'static,
    ) -> std::result::Result<Box<dyn OutputStream>, String> {
        let stream = self.build_output_stream(
            config,
            move |out, _| fill(out),
            move |e| fail(e.to_string()),
            None,
        );
        Ok(Box::new(stream.map_err(|e| e.to_string())?))
    }
}

impl OutputStream for cpal::Stream {
    fn play(&self) -> std::result::Result<(), String> {
        StreamTrait::play(self).map_err(|e| e.to_string())
    }

    fn pause(&self) -> std::result::Result<(), String> {
        StreamTrait::pause(self).map_err(|e| e.to_string())
    }
}

/// A raw-PCM adapter for the system default output device.
///
/// The device must natively accept the media sample rate and channel count;
/// zvidlib never silently resamples or remixes the synchronized stream.
pub struct DefaultAudioOutput {
    stream: Box<dyn OutputStream>,
    state: Arc<Mutex<OutputState>>,
    clock: Arc<AtomicU64>,
    failure: Arc<Mutex<Option<String>>>,
    channels: u16,
}

impl DefaultAudioOutput {
    pub fn open(sample_rate: u32, channels: u16) -> Result<Self> {
        Self::open_on(
            cpal::default_host().default_output_device(),
            sample_rate,
            channels,
        )
    }

    fn open_on(device: Option<impl OutputDevice>, sample_rate: u32, channels: u16) -> Result<Self> {
        let device = device
            .ok_or_else(|| unsupported("no default native audio output device is available"))?;
        let sample_format = select_output_format(
            device.output_configs().map_err(|error| {
                unsupported(format!("cannot query native audio output: {error}"))
            })?,
            sample_rate,
            channels,
        )
        .map_err(|offered| {
            if offered.is_empty() {
                unsupported(format!(
                    "default audio device does not support {sample_rate} Hz with {channels} channels"
                ))
            } else {
                let offered: Vec<String> =
                    offered.iter().map(SampleFormat::to_string).collect();
                unsupported(format!(
                    "default audio device supports {sample_rate} Hz with {channels} channels \
                     only in unsupported sample formats: {}",
                    offered.join(", ")
                ))
            }
        })?;
        let config = StreamConfig {
            channels,
            sample_rate: cpal::SampleRate(sample_rate),
            buffer_size: cpal::BufferSize::Default,
        };
        let output = OutputParts {
            state: Arc::new(Mutex::new(OutputState {
                queued: VecDeque::new(),
                generation: 0,
            })),
            clock: Arc::new(AtomicU64::new(0)),
            failure: Arc::new(Mutex::new(None)),
        };
        // `select_output_format` only ever returns one of
        // `OUTPUT_SAMPLE_FORMATS`, all of which are matched here; the
        // `#[non_exhaustive]` catch-all shares the `f64` arm rather than
        // adding an arm no `cpal` format can reach.
        let stream = match sample_format {
            SampleFormat::F32 => output.open_stream::<f32>(&device, &config),
            SampleFormat::I16 => output.open_stream::<i16>(&device, &config),
            SampleFormat::I32 => output.open_stream::<i32>(&device, &config),
            SampleFormat::U16 => output.open_stream::<u16>(&device, &config),
            SampleFormat::I8 => output.open_stream::<i8>(&device, &config),
            SampleFormat::U8 => output.open_stream::<u8>(&device, &config),
            SampleFormat::I64 => output.open_stream::<i64>(&device, &config),
            SampleFormat::U32 => output.open_stream::<u32>(&device, &config),
            SampleFormat::U64 => output.open_stream::<u64>(&device, &config),
            _ => output.open_stream::<f64>(&device, &config),
        }
        .map_err(|error| unsupported(format!("cannot open native audio output: {error}")))?;
        Ok(Self {
            stream,
            state: output.state,
            clock: output.clock,
            failure: output.failure,
            channels,
        })
    }

    fn check_failure(&self) -> Result<()> {
        if let Some(message) = self.failure.lock().expect("audio failure lock").as_ref() {
            Err(Error::new(ErrorKind::Io, message.clone()))
        } else {
            Ok(())
        }
    }
}

impl AudioOutputBackend for DefaultAudioOutput {
    fn clock_samples(&self) -> u64 {
        self.clock.load(Ordering::Acquire)
    }

    fn start(&mut self, _media_sample: u64) -> Result<()> {
        self.check_failure()?;
        self.stream
            .play()
            .map_err(|error| io(format!("cannot start native audio output: {error}")))
    }

    fn schedule(&mut self, buffer: AudioBuffer, generation: u64) -> Result<()> {
        self.check_failure()?;
        if buffer.channels != self.channels {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "scheduled PCM channel count does not match the audio device",
            ));
        }
        let mut state = self.state.lock().expect("audio output lock");
        if generation != state.generation {
            return Err(Error::new(
                ErrorKind::Canceled,
                "scheduled PCM belongs to a canceled playback generation",
            ));
        }
        state.queued.push_back(QueuedPcm {
            samples: buffer.samples,
            cursor: 0,
        });
        Ok(())
    }

    fn cancel_queued(&mut self, generation: u64) -> Result<()> {
        let mut state = self.state.lock().expect("audio output lock");
        state.queued.clear();
        state.generation = generation;
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        self.stream
            .pause()
            .map_err(|error| io(format!("cannot stop native audio output: {error}")))
    }
}

/// The state [`DefaultAudioOutput`] shares with its device stream's callbacks.
struct OutputParts {
    state: Arc<Mutex<OutputState>>,
    clock: Arc<AtomicU64>,
    failure: Arc<Mutex<Option<String>>>,
}

impl OutputParts {
    fn open_stream<T: SizedSample + FromSample<f32>>(
        &self,
        device: &impl OutputDevice,
        config: &StreamConfig,
    ) -> std::result::Result<Box<dyn OutputStream>, String> {
        let state = Arc::clone(&self.state);
        let clock = Arc::clone(&self.clock);
        let channels = u64::from(config.channels);
        let failure = Arc::clone(&self.failure);
        device.open_stream(
            config,
            move |output: &mut [T]| {
                fill_output(&mut state.lock().expect("audio output lock"), output);
                clock.fetch_add(output.len() as u64 / channels, Ordering::Release);
            },
            move |error| {
                *failure.lock().expect("audio failure lock") =
                    Some(format!("native audio output failed: {error}"));
            },
        )
    }
}

/// Writes queued PCM into one device buffer, converted to the device's sample
/// format, and silence once the queue runs dry.
fn fill_output<T: FromSample<f32>>(state: &mut OutputState, output: &mut [T]) {
    for destination in output.iter_mut() {
        let value = loop {
            let Some(front) = state.queued.front_mut() else {
                break 0.0;
            };
            if front.cursor < front.samples.len() {
                let value = front.samples[front.cursor];
                front.cursor += 1;
                break value;
            }
            state.queued.pop_front();
        };
        *destination = T::from_sample(value);
    }
}

/// Output sample formats the PCM writer can convert an `f32` sample into, most
/// preferred first.
///
/// `f32` leads because that is what the decoder already holds, so the device
/// takes the samples unconverted; the integer formats follow in descending
/// precision. Every format `cpal` can name is here, so a device is only turned
/// away for its rate or channel count.
const OUTPUT_SAMPLE_FORMATS: [SampleFormat; 10] = [
    SampleFormat::F32,
    SampleFormat::I16,
    SampleFormat::I32,
    SampleFormat::F64,
    SampleFormat::U16,
    SampleFormat::I8,
    SampleFormat::U8,
    SampleFormat::I64,
    SampleFormat::U32,
    SampleFormat::U64,
];

/// Picks the sample format to open the default device in.
///
/// A device advertises one configuration per sample format it accepts, in an
/// order that is the platform's business and not a preference: Windows WASAPI
/// can lead with `u8` on a device that also offers `f32`. So the configurations
/// matching the media's rate and channel count are ranked by
/// [`OUTPUT_SAMPLE_FORMATS`] rather than taken first-come.
///
/// The error carries the formats that did match the rate and channel count but
/// that the writer cannot convert into, which is empty when nothing matched at
/// all.
fn select_output_format(
    supported: impl IntoIterator<Item = SupportedStreamConfigRange>,
    sample_rate: u32,
    channels: u16,
) -> std::result::Result<SampleFormat, Vec<SampleFormat>> {
    let offered: Vec<SampleFormat> = supported
        .into_iter()
        .filter(|config| {
            config.channels() == channels
                && config.min_sample_rate().0 <= sample_rate
                && config.max_sample_rate().0 >= sample_rate
        })
        .map(|config| config.sample_format())
        .collect();
    OUTPUT_SAMPLE_FORMATS
        .into_iter()
        .find(|format| offered.contains(format))
        .ok_or(offered)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}

fn io(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Io, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config_range(
        channels: u16,
        min_rate: u32,
        max_rate: u32,
        format: SampleFormat,
    ) -> SupportedStreamConfigRange {
        SupportedStreamConfigRange::new(
            channels,
            cpal::SampleRate(min_rate),
            cpal::SampleRate(max_rate),
            cpal::SupportedBufferSize::Unknown,
            format,
        )
    }

    #[test]
    fn output_format_ranks_by_preference_rather_than_by_the_device_enumeration_order() {
        // A Windows device that lists `u8` first is still opened in `f32`;
        // taking the first matching configuration turned that device away.
        let supported = vec![
            config_range(2, 48_000, 48_000, SampleFormat::U8),
            config_range(2, 44_100, 48_000, SampleFormat::I16),
            config_range(2, 8_000, 192_000, SampleFormat::F32),
        ];
        assert_eq!(
            select_output_format(supported, 48_000, 2),
            Ok(SampleFormat::F32)
        );
    }

    #[test]
    fn output_format_accepts_a_device_that_offers_only_one_narrow_format() {
        for format in OUTPUT_SAMPLE_FORMATS {
            let supported = vec![config_range(2, 48_000, 48_000, format)];
            assert_eq!(select_output_format(supported, 48_000, 2), Ok(format));
        }
    }

    #[test]
    fn output_format_ignores_configs_with_the_wrong_rate_or_channel_count() {
        let supported = vec![
            config_range(1, 8_000, 192_000, SampleFormat::F32),
            config_range(2, 8_000, 44_100, SampleFormat::F64),
            config_range(2, 48_000, 48_000, SampleFormat::I16),
        ];
        assert_eq!(
            select_output_format(supported, 48_000, 2),
            Ok(SampleFormat::I16)
        );
    }

    #[test]
    fn output_format_reports_no_offered_format_when_the_rate_is_unavailable() {
        let supported = vec![config_range(2, 8_000, 44_100, SampleFormat::F32)];
        assert_eq!(select_output_format(supported, 48_000, 2), Err(Vec::new()));
    }
}
