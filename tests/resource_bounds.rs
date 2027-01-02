//! Resource bounds for untrusted media (#949): every demuxer and decoder
//! entry point, run with default options against inputs built to amplify
//! memory, must stay within `A + K * input_len` bytes of peak allocation,
//! finish within a fixed time, and return `Ok` or `Err` without panicking.
//!
//! The inputs come from three places:
//!
//! - generated amplification inputs ([`mp4`], [`webm`], [`mp3`]): for every
//!   count- or size-bearing field a parser reads, the field at its limit and
//!   the payload at its minimum, repeated across boxes, fragments, clusters
//!   and tracks;
//! - the checked-in malformed corpus in `tests/resource_bounds/corpus/` and
//!   the repository's media fixtures, each run through every entry point;
//! - a fixed-seed mutation pass ([`mutate`]) of byte flips and length-field
//!   inflation over those fixtures, for the demuxers and the decoders.
//!
//! [`sites`] keeps the generated matrix honest: every `count(` and
//! `ensure_allocation(` call site in `crates/zvidlib-container/src` must be
//! named by at least one case, so a new site fails here until it has a row.
//!
//! Each case runs in a child process of this binary, which counts every
//! allocation through [`alloc::Tracking`] and refuses any that would cross
//! the case's bound, so a regression fails quickly instead of exhausting the
//! machine, and an abort costs one case rather than the run. The target is
//! `test = false`, so `cargo test` skips it; CI's `resource-bounds` job runs
//! it in release mode with `cargo test --release --test resource_bounds`.
//! Arguments that do not start with `-` filter cases by substring, and
//! `RESOURCE_BOUNDS_JOBS` sets how many cases run at once (default 4).

#![cfg(not(target_arch = "wasm32"))]

#[path = "resource_bounds/alloc.rs"]
mod alloc;
#[path = "resource_bounds/decoders.rs"]
mod decoders;
#[path = "resource_bounds/dolby_vision.rs"]
mod dolby_vision;
#[path = "resource_bounds/mp3.rs"]
mod mp3;
#[path = "resource_bounds/mp4.rs"]
mod mp4;
#[path = "resource_bounds/mutate.rs"]
mod mutate;
#[path = "resource_bounds/sites.rs"]
mod sites;
#[path = "resource_bounds/webm.rs"]
mod webm;

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::process::{Command, ExitCode, Stdio};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

#[global_allocator]
static ALLOCATOR: alloc::Tracking = alloc::Tracking;

/// Bytes any entry point may allocate whatever its input: fixed tables,
/// decoder state, one small picture.
pub const BASE_BYTES: usize = 64 * 1024 * 1024;
/// Bytes it may allocate per input byte. The densest index #948 still
/// allows, one fragment sample per source byte, costs about 72.
pub const BYTES_PER_INPUT_BYTE: usize = 128;
/// The longest one call may take.
pub const CALL_TIME_LIMIT: Duration = Duration::from_secs(20);
/// The longest one case, all of its calls together, may take.
const CASE_TIME_LIMIT: Duration = Duration::from_secs(600);

const CASE_ENV: &str = "RESOURCE_BOUNDS_CASE";

/// The peak allocation `input_len` bytes of input may cost.
pub fn bound(input_len: usize) -> usize {
    BASE_BYTES.saturating_add(BYTES_PER_INPUT_BYTE.saturating_mul(input_len))
}

/// One row of the matrix.
pub struct Case {
    pub name: String,
    /// The `count(` / `ensure_allocation(` call sites, as [`sites`] names
    /// them, whose amplification this case drives.
    pub covers: &'static [&'static str],
    pub run: Box<dyn Fn(&mut Meter)>,
}

impl Case {
    pub fn new(
        name: impl Into<String>,
        covers: &'static [&'static str],
        run: impl Fn(&mut Meter) + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            covers,
            run: Box::new(run),
        }
    }
}

/// Measures calls inside a child process.
pub struct Meter {
    calls: usize,
    worst_peak: usize,
    worst_ratio: f64,
    worst_label: String,
}

impl Meter {
    fn new() -> Self {
        Self {
            calls: 0,
            worst_peak: 0,
            worst_ratio: 0.0,
            worst_label: String::new(),
        }
    }

    /// Runs `call` on `input_len` bytes of input already allocated, and
    /// exits the child with a report when it breaks a bound.
    pub fn measure<T>(&mut self, label: &str, input_len: usize, call: impl FnOnce() -> T) {
        let limit = bound(input_len);
        let baseline = alloc::reset(limit);
        let started = Instant::now();
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| drop(call())));
        let elapsed = started.elapsed();
        let (peak, refused) = alloc::finish(baseline);
        self.calls += 1;
        let ratio = peak as f64 / limit as f64;
        if ratio > self.worst_ratio {
            self.worst_ratio = ratio;
            self.worst_peak = peak;
            self.worst_label = label.to_owned();
        }
        let failure = if outcome.is_err() {
            Some("panicked".to_owned())
        } else if refused || peak > limit {
            Some(format!(
                "allocated past its bound of {limit} bytes for {input_len} input bytes"
            ))
        } else if elapsed > CALL_TIME_LIMIT {
            Some(format!("took {elapsed:?}, over {CALL_TIME_LIMIT:?}"))
        } else {
            None
        };
        if let Some(failure) = failure {
            println!("VIOLATION {label}: {failure} (peak {peak})");
            std::process::exit(1);
        }
    }
}

pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(mp4::cases());
    cases.extend(webm::cases());
    cases.extend(mp3::cases());
    cases.extend(mutate::cases());
    cases.extend(decoders::cases());
    cases.extend(dolby_vision::cases());
    cases
}

fn main() -> ExitCode {
    if let Ok(name) = std::env::var(CASE_ENV) {
        return run_child(&name);
    }
    let filters: Vec<String> = std::env::args()
        .skip(1)
        .filter(|argument| !argument.starts_with('-'))
        .collect();
    let list = std::env::args().any(|argument| argument == "--list");
    let cases = cases();
    if list {
        for case in &cases {
            println!("{}: test", case.name);
        }
        return ExitCode::SUCCESS;
    }

    let mut failures = Vec::new();
    if filters.is_empty()
        || filters
            .iter()
            .any(|filter| "call-site coverage".contains(filter))
    {
        match sites::check(&cases) {
            Ok(count) => println!("ok   call-site coverage ({count} call sites)"),
            Err(message) => {
                println!("FAIL call-site coverage\n{message}");
                failures.push("call-site coverage".to_owned());
            }
        }
    }
    let exe = std::env::current_exe().expect("the test binary's path");
    let selected: Vec<&str> = cases
        .iter()
        .filter(|case| filters.is_empty() || filters.iter().any(|f| case.name.contains(f)))
        .map(|case| case.name.as_str())
        .collect();
    // Cases run in parallel child processes; the largest peaks a few GB.
    let jobs = std::env::var("RESOURCE_BOUNDS_JOBS")
        .ok()
        .and_then(|jobs| jobs.parse().ok())
        .unwrap_or(4_usize)
        .max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(name) = selected.get(index) else {
                        break;
                    };
                    let result = run_parent(&exe, name);
                    match &result {
                        Ok(summary) => println!("ok   {name} {summary}"),
                        Err(message) => println!("FAIL {name}\n{message}"),
                    }
                    results.lock().unwrap().push((index, result.is_ok()));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort();
    failures.extend(
        results
            .into_iter()
            .filter(|(_, ok)| !ok)
            .map(|(index, _)| selected[index].to_owned()),
    );
    if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        println!("\n{} case(s) broke a resource bound:", failures.len());
        for name in &failures {
            println!("  {name}");
        }
        ExitCode::FAILURE
    }
}

fn run_child(name: &str) -> ExitCode {
    let cases = cases();
    let case = cases
        .iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("no case is named {name}"));
    // A panic is a failure the meter reports; the default hook's message
    // still says where it was.
    let mut meter = Meter::new();
    (case.run)(&mut meter);
    println!(
        "RESULT calls={} worst_peak={} worst_ratio={:.3} worst={}",
        meter.calls, meter.worst_peak, meter.worst_ratio, meter.worst_label
    );
    ExitCode::SUCCESS
}

fn run_parent(exe: &std::path::Path, name: &str) -> Result<String, String> {
    let mut child = Command::new(exe)
        .env(CASE_ENV, name)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("could not start the case: {error}"))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let stdout = std::thread::spawn(move || read_all(stdout));
    let stderr = std::thread::spawn(move || read_all(stderr));
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            break Some(status);
        }
        if started.elapsed() > CASE_TIME_LIMIT {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let stdout = stdout.join().unwrap_or_default();
    let stderr = stderr.join().unwrap_or_default();
    let tail = |text: &str| {
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(12)..].join("\n")
    };
    match status {
        None => Err(format!(
            "  timed out after {CASE_TIME_LIMIT:?}\n{}",
            tail(&stderr)
        )),
        Some(status) if status.success() => Ok(stdout
            .lines()
            .find_map(|line| line.strip_prefix("RESULT "))
            .unwrap_or("")
            .to_owned()),
        Some(status) => Err(format!(
            "  exited with {status}\n{}\n{}",
            tail(&stdout),
            tail(&stderr)
        )),
    }
}

fn read_all(mut reader: impl std::io::Read) -> String {
    let mut bytes = Vec::new();
    let _ = reader.read_to_end(&mut bytes);
    String::from_utf8_lossy(&bytes).into_owned()
}
