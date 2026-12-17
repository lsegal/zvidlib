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
/// Every `cpal` device implements it (`cpal::Device` is the only one outside
/// tests); the seam lets the format negotiation, stream setup, and error
/// reporting run without audio hardware.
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

/// Implemented for every `cpal` device rather than only `cpal::Device`, so a
/// fake `cpal` device drives this adapter on hosts without audio hardware.
impl<D> OutputDevice for D
where
    D: DeviceTrait,
    D::Stream: 'static,
{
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

impl<S: StreamTrait> OutputStream for S {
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
        .ok_or_else(|| {
            unsupported(format!(
                "default audio device does not support {sample_rate} Hz with {channels} channels \
                 in a sample format zvidlib can write"
            ))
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
fn fill_output<T: SizedSample + FromSample<f32>>(state: &mut OutputState, output: &mut [T]) {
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
/// Returns `None` when no configuration matches the rate and channel count in
/// a format the writer can convert into.
fn select_output_format(
    supported: impl IntoIterator<Item = SupportedStreamConfigRange>,
    sample_rate: u32,
    channels: u16,
) -> Option<SampleFormat> {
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
    use cpal::Sample;

    /// Fills one device buffer of `len` samples and reads it back as `f64`.
    type Fill = Box<dyn FnMut(usize) -> Vec<f64> + Send>;
    type Fail = Box<dyn FnMut(String) + Send>;

    /// What the fake device and its stream saw, shared with the test.
    #[derive(Default)]
    struct Recorded {
        format: Option<SampleFormat>,
        config: Option<StreamConfig>,
        fill: Option<Fill>,
        fail: Option<Fail>,
        played: usize,
        paused: usize,
    }

    #[derive(Clone)]
    struct FakeDevice {
        configs: std::result::Result<Vec<SupportedStreamConfigRange>, String>,
        open_error: Option<String>,
        play_error: Option<String>,
        pause_error: Option<String>,
        recorded: Arc<Mutex<Recorded>>,
    }

    impl FakeDevice {
        fn offering(configs: Vec<SupportedStreamConfigRange>) -> Self {
            Self {
                configs: Ok(configs),
                open_error: None,
                play_error: None,
                pause_error: None,
                recorded: Arc::default(),
            }
        }

        fn stereo(format: SampleFormat) -> Self {
            Self::offering(vec![config_range(2, 8_000, 192_000, format)])
        }

        fn fill(&self, len: usize) -> Vec<f64> {
            let mut recorded = self.recorded.lock().unwrap();
            (recorded.fill.as_mut().expect("stream opened"))(len)
        }

        fn fail(&self, message: &str) {
            let mut recorded = self.recorded.lock().unwrap();
            (recorded.fail.as_mut().expect("stream opened"))(message.to_owned());
        }
    }

    impl OutputDevice for FakeDevice {
        fn output_configs(&self) -> std::result::Result<Vec<SupportedStreamConfigRange>, String> {
            self.configs.clone()
        }

        fn open_stream<T: SizedSample + FromSample<f32>>(
            &self,
            config: &StreamConfig,
            mut fill: impl FnMut(&mut [T]) + Send + 'static,
            fail: impl FnMut(String) + Send + 'static,
        ) -> std::result::Result<Box<dyn OutputStream>, String> {
            if let Some(error) = &self.open_error {
                return Err(error.clone());
            }
            let mut recorded = self.recorded.lock().unwrap();
            recorded.format = Some(T::FORMAT);
            recorded.config = Some(config.clone());
            recorded.fill = Some(Box::new(move |len| {
                let mut buffer = vec![T::EQUILIBRIUM; len];
                fill(&mut buffer);
                buffer
                    .into_iter()
                    .map(|sample| sample.to_float_sample().to_sample::<f64>())
                    .collect()
            }));
            recorded.fail = Some(Box::new(fail));
            Ok(Box::new(self.clone()))
        }
    }

    impl OutputStream for FakeDevice {
        fn play(&self) -> std::result::Result<(), String> {
            self.recorded.lock().unwrap().played += 1;
            self.play_error.clone().map_or(Ok(()), Err)
        }

        fn pause(&self) -> std::result::Result<(), String> {
            self.recorded.lock().unwrap().paused += 1;
            self.pause_error.clone().map_or(Ok(()), Err)
        }
    }

    fn open(device: &FakeDevice) -> Result<DefaultAudioOutput> {
        DefaultAudioOutput::open_on(Some(device.clone()), 48_000, 2)
    }

    fn open_error(device: Option<FakeDevice>) -> Error {
        DefaultAudioOutput::open_on(device, 48_000, 2)
            .err()
            .expect("the device should be refused")
    }

    fn stereo(samples: &[f32]) -> AudioBuffer {
        let frames = samples.len() as u64 / 2;
        AudioBuffer {
            range: crate::SampleRange {
                start: 0,
                end: frames,
            },
            sample_rate: 48_000,
            channels: 2,
            samples: samples.to_vec(),
        }
    }

    fn assert_error(error: Error, kind: ErrorKind, message: &str) {
        assert_eq!(error.kind(), kind);
        assert!(
            error.to_string().contains(message),
            "{error} does not mention {message:?}"
        );
    }

    #[test]
    fn open_reports_a_missing_default_device_as_unsupported() {
        assert_error(
            open_error(None),
            ErrorKind::Unsupported,
            "no default native audio output device",
        );
    }

    #[test]
    fn open_reports_a_failed_configuration_query_as_unsupported() {
        let mut device = FakeDevice::offering(Vec::new());
        device.configs = Err("device unplugged".into());
        assert_error(
            open_error(Some(device)),
            ErrorKind::Unsupported,
            "cannot query native audio output: device unplugged",
        );
    }

    #[test]
    fn open_refuses_a_device_without_the_media_rate_and_channel_count() {
        let device = FakeDevice::offering(vec![
            config_range(2, 8_000, 44_100, SampleFormat::F32),
            config_range(6, 48_000, 48_000, SampleFormat::F32),
        ]);
        assert_error(
            open_error(Some(device.clone())),
            ErrorKind::Unsupported,
            "does not support 48000 Hz with 2 channels",
        );
        assert!(device.recorded.lock().unwrap().format.is_none());
    }

    #[test]
    fn open_reports_a_stream_the_device_will_not_build_as_unsupported() {
        let mut device = FakeDevice::stereo(SampleFormat::F32);
        device.open_error = Some("device busy".into());
        assert_error(
            open_error(Some(device)),
            ErrorKind::Unsupported,
            "cannot open native audio output: device busy",
        );
    }

    #[test]
    fn open_builds_the_stream_in_the_negotiated_format_at_the_media_rate() {
        for format in OUTPUT_SAMPLE_FORMATS {
            let device = FakeDevice::stereo(format);
            let output = open(&device).expect("open");
            assert_eq!(output.clock_samples(), 0);
            let recorded = device.recorded.lock().unwrap();
            assert_eq!(recorded.format, Some(format));
            assert_eq!(
                recorded.config,
                Some(StreamConfig {
                    channels: 2,
                    sample_rate: cpal::SampleRate(48_000),
                    buffer_size: cpal::BufferSize::Default,
                })
            );
            assert_eq!((recorded.played, recorded.paused), (0, 0));
        }
    }

    #[test]
    fn callback_plays_queued_pcm_in_order_then_silence_and_counts_frames() {
        let device = FakeDevice::stereo(SampleFormat::F32);
        let mut output = open(&device).expect("open");
        output
            .schedule(stereo(&[0.5, -0.5, 0.25, -0.25]), 0)
            .unwrap();
        output.schedule(stereo(&[]), 0).unwrap();
        output.schedule(stereo(&[1.0, -1.0]), 0).unwrap();

        assert_eq!(device.fill(4), [0.5, -0.5, 0.25, -0.25]);
        assert_eq!(output.clock_samples(), 2);
        // The empty buffer is skipped, and the queue runs dry mid-buffer.
        assert_eq!(device.fill(6), [1.0, -1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(output.clock_samples(), 5);
        assert_eq!(device.fill(2), [0.0, 0.0]);
        assert_eq!(output.clock_samples(), 6);
    }

    #[test]
    fn callback_converts_samples_into_an_integer_device_format() {
        let device = FakeDevice::stereo(SampleFormat::I16);
        let mut output = open(&device).expect("open");
        output.schedule(stereo(&[0.5, -1.0]), 0).unwrap();
        assert_eq!(device.fill(4), [0.5, -1.0, 0.0, 0.0]);
        assert_eq!(output.clock_samples(), 2);
    }

    #[test]
    fn start_and_stop_play_and_pause_the_stream() {
        let device = FakeDevice::stereo(SampleFormat::F32);
        let mut output = open(&device).expect("open");
        output.start(0).unwrap();
        output.stop().unwrap();
        let recorded = device.recorded.lock().unwrap();
        assert_eq!((recorded.played, recorded.paused), (1, 1));
    }

    #[test]
    fn start_and_stop_report_stream_failures_as_io_errors() {
        let mut device = FakeDevice::stereo(SampleFormat::F32);
        device.play_error = Some("play refused".into());
        device.pause_error = Some("pause refused".into());
        let mut output = open(&device).expect("open");
        assert_error(
            output.start(0).unwrap_err(),
            ErrorKind::Io,
            "cannot start native audio output: play refused",
        );
        assert_error(
            output.stop().unwrap_err(),
            ErrorKind::Io,
            "cannot stop native audio output: pause refused",
        );
    }

    #[test]
    fn a_stream_error_fails_later_start_and_schedule_calls() {
        let device = FakeDevice::stereo(SampleFormat::F32);
        let mut output = open(&device).expect("open");
        device.fail("device disconnected");
        let message = "native audio output failed: device disconnected";
        assert_error(output.start(0).unwrap_err(), ErrorKind::Io, message);
        assert_error(
            output.schedule(stereo(&[0.0, 0.0]), 0).unwrap_err(),
            ErrorKind::Io,
            message,
        );
        assert_eq!(device.recorded.lock().unwrap().played, 0);
    }

    #[test]
    fn schedule_refuses_pcm_with_the_wrong_channel_count() {
        let device = FakeDevice::stereo(SampleFormat::F32);
        let mut output = open(&device).expect("open");
        let mono = AudioBuffer {
            range: crate::SampleRange { start: 0, end: 1 },
            sample_rate: 48_000,
            channels: 1,
            samples: vec![0.5],
        };
        assert_error(
            output.schedule(mono, 0).unwrap_err(),
            ErrorKind::InvalidInput,
            "channel count does not match",
        );
        assert_eq!(device.fill(2), [0.0, 0.0]);
    }

    #[test]
    fn cancel_queued_drops_pending_pcm_and_refuses_the_old_generation() {
        let device = FakeDevice::stereo(SampleFormat::F32);
        let mut output = open(&device).expect("open");
        output.schedule(stereo(&[0.5, 0.5, 0.25, 0.25]), 0).unwrap();
        assert_eq!(device.fill(2), [0.5, 0.5]);

        output.cancel_queued(1).unwrap();
        assert_error(
            output.schedule(stereo(&[1.0, 1.0]), 0).unwrap_err(),
            ErrorKind::Canceled,
            "canceled playback generation",
        );
        output.schedule(stereo(&[-0.5, -0.5]), 1).unwrap();
        assert_eq!(device.fill(4), [-0.5, -0.5, 0.0, 0.0]);
        assert_eq!(output.clock_samples(), 3);
    }

    #[test]
    fn default_device_either_opens_or_reports_unsupported() {
        // CI hosts have no audio hardware and developer machines do; both
        // must end in an open output or an `Unsupported` error, never a panic.
        let kind = DefaultAudioOutput::open(48_000, 2).err().map(|e| e.kind());
        assert!(
            matches!(kind, None | Some(ErrorKind::Unsupported)),
            "{kind:?}"
        );
    }

    /// Set in the child process [`alsa_null_default_device_plays_queued_pcm`]
    /// starts, whose ALSA configuration points the default PCM at `null`.
    #[cfg(target_os = "linux")]
    const ALSA_NULL_CHILD: &str = "ZVIDLIB_TEST_ALSA_NULL_DEFAULT";

    /// ALSA's `null` PCM accepts any configuration and discards what it is
    /// given, so a Linux host without audio hardware still runs the real
    /// `cpal` stream end to end once the default PCM points at it. ALSA reads
    /// its configuration once per process, so the test reruns itself in a
    /// child process whose `HOME` holds an `.asoundrc` doing that.
    #[cfg(target_os = "linux")]
    #[test]
    fn alsa_null_default_device_plays_queued_pcm() {
        use std::time::{Duration, Instant};

        if std::env::var_os(ALSA_NULL_CHILD).is_none() {
            let home =
                std::env::temp_dir().join(format!("zvidlib-alsa-null-{}", std::process::id()));
            std::fs::create_dir_all(&home).unwrap();
            std::fs::write(home.join(".asoundrc"), "pcm.!default { type null }\n").unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "native_audio::tests::alsa_null_default_device_plays_queued_pcm",
                ])
                .args(["--nocapture", "--test-threads=1"])
                .env(ALSA_NULL_CHILD, "1")
                .env("HOME", &home)
                .env("XDG_CONFIG_HOME", &home)
                .status()
                .unwrap();
            std::fs::remove_dir_all(&home).unwrap();
            assert!(status.success(), "the child test failed: {status}");
            return;
        }
        let mut output = DefaultAudioOutput::open(48_000, 2).expect("open ALSA's null PCM");
        output.schedule(stereo(&[0.25; 9_600]), 0).unwrap();
        output.start(0).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while output.clock_samples() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        output.stop().unwrap();
        assert!(output.clock_samples() > 0, "the null PCM never pulled PCM");
    }

    /// A `cpal` device without hardware behind it, so the `cpal` adapters run
    /// on hosts with no audio output (Windows CI has none). Its stream reports
    /// a stream error as soon as it is built when `stream_error` is set.
    struct CpalDevice {
        configs: bool,
        builds: bool,
        stream_error: bool,
        stream: CpalStream,
    }

    #[derive(Clone, Copy)]
    struct CpalStream {
        works: bool,
    }

    impl CpalDevice {
        fn new(stream: CpalStream) -> Self {
            Self {
                configs: true,
                builds: true,
                stream_error: false,
                stream,
            }
        }
    }

    /// The input side of [`DeviceTrait`], which an output never touches.
    macro_rules! no_input {
        () => {
            fn name(&self) -> std::result::Result<String, cpal::DeviceNameError> {
                unreachable!()
            }
            fn supported_input_configs(
                &self,
            ) -> std::result::Result<Self::SupportedInputConfigs, cpal::SupportedStreamConfigsError>
            {
                unreachable!()
            }
            fn default_input_config(
                &self,
            ) -> std::result::Result<cpal::SupportedStreamConfig, cpal::DefaultStreamConfigError> {
                unreachable!()
            }
            fn default_output_config(
                &self,
            ) -> std::result::Result<cpal::SupportedStreamConfig, cpal::DefaultStreamConfigError> {
                unreachable!()
            }
            fn build_input_stream_raw<D, E>(
                &self,
                _: &StreamConfig,
                _: SampleFormat,
                _: D,
                _: E,
                _: Option<std::time::Duration>,
            ) -> std::result::Result<Self::Stream, cpal::BuildStreamError>
            where
                D: FnMut(&cpal::Data, &cpal::InputCallbackInfo) + Send + 'static,
                E: FnMut(cpal::StreamError) + Send + 'static,
            {
                unreachable!()
            }
        };
    }

    impl DeviceTrait for CpalDevice {
        type SupportedInputConfigs = std::vec::IntoIter<SupportedStreamConfigRange>;
        type SupportedOutputConfigs = std::vec::IntoIter<SupportedStreamConfigRange>;
        type Stream = CpalStream;

        no_input!();

        fn supported_output_configs(
            &self,
        ) -> std::result::Result<Self::SupportedOutputConfigs, cpal::SupportedStreamConfigsError>
        {
            self.configs
                .then(|| vec![config_range(2, 8_000, 192_000, SampleFormat::F32)].into_iter())
                .ok_or(cpal::SupportedStreamConfigsError::DeviceNotAvailable)
        }

        fn build_output_stream_raw<D, E>(
            &self,
            _: &StreamConfig,
            _: SampleFormat,
            _: D,
            mut error_callback: E,
            _: Option<std::time::Duration>,
        ) -> std::result::Result<Self::Stream, cpal::BuildStreamError>
        where
            D: FnMut(&mut cpal::Data, &cpal::OutputCallbackInfo) + Send + 'static,
            E: FnMut(cpal::StreamError) + Send + 'static,
        {
            if self.stream_error {
                error_callback(cpal::StreamError::DeviceNotAvailable);
            }
            self.builds
                .then_some(self.stream)
                .ok_or(cpal::BuildStreamError::DeviceNotAvailable)
        }
    }

    impl StreamTrait for CpalStream {
        fn play(&self) -> std::result::Result<(), cpal::PlayStreamError> {
            self.works
                .then_some(())
                .ok_or(cpal::PlayStreamError::DeviceNotAvailable)
        }

        fn pause(&self) -> std::result::Result<(), cpal::PauseStreamError> {
            self.works
                .then_some(())
                .ok_or(cpal::PauseStreamError::DeviceNotAvailable)
        }
    }

    fn open_cpal(device: CpalDevice) -> Result<DefaultAudioOutput> {
        DefaultAudioOutput::open_on(Some(device), 48_000, 2)
    }

    #[test]
    fn cpal_device_adapter_reports_query_and_build_failures() {
        let refused = |device| {
            open_cpal(device)
                .err()
                .expect("the device should be refused")
        };
        let unqueryable = CpalDevice {
            configs: false,
            ..CpalDevice::new(CpalStream { works: true })
        };
        assert_error(
            refused(unqueryable),
            ErrorKind::Unsupported,
            "cannot query native audio output",
        );
        let unbuildable = CpalDevice {
            builds: false,
            ..CpalDevice::new(CpalStream { works: true })
        };
        assert_error(
            refused(unbuildable),
            ErrorKind::Unsupported,
            "cannot open native audio output",
        );
    }

    #[test]
    fn cpal_stream_adapter_plays_pauses_and_reports_failures() {
        let mut output = open_cpal(CpalDevice::new(CpalStream { works: true })).unwrap();
        output.start(0).unwrap();
        output.stop().unwrap();

        let mut output = open_cpal(CpalDevice::new(CpalStream { works: false })).unwrap();
        assert_error(
            output.start(0).unwrap_err(),
            ErrorKind::Io,
            "cannot start native audio output",
        );
        assert_error(
            output.stop().unwrap_err(),
            ErrorKind::Io,
            "cannot stop native audio output",
        );

        let failing = CpalDevice {
            stream_error: true,
            ..CpalDevice::new(CpalStream { works: true })
        };
        assert_error(
            open_cpal(failing).unwrap().start(0).unwrap_err(),
            ErrorKind::Io,
            "native audio output failed",
        );
    }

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
            Some(SampleFormat::F32)
        );
    }

    #[test]
    fn output_format_accepts_a_device_that_offers_only_one_narrow_format() {
        for format in OUTPUT_SAMPLE_FORMATS {
            let supported = vec![config_range(2, 48_000, 48_000, format)];
            assert_eq!(select_output_format(supported, 48_000, 2), Some(format));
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
            Some(SampleFormat::I16)
        );
    }

    #[test]
    fn output_format_reports_no_offered_format_when_the_rate_is_unavailable() {
        let supported = vec![config_range(2, 8_000, 44_100, SampleFormat::F32)];
        assert_eq!(select_output_format(supported, 48_000, 2), None);
    }
}
