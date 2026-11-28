//! Decodes an Annex B H.264 stream to raw I420 (development aid).
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let mut out = std::fs::File::create(&args[2]).unwrap();
    let mut decoder = zvidlib_h264::H264Decoder::new();
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut count = 0;
    for (k, &start) in starts.iter().enumerate() {
        let mut end = starts.get(k + 1).map_or(data.len(), |&s| s - 3);
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if let Err(e) = decoder.decode_nal(&data[start..end]) {
            eprintln!("NAL {k}: {e}");
            std::process::exit(1);
        }
        for p in decoder.take_output() {
            for plane in &p.planes {
                out.write_all(plane).unwrap();
            }
            count += 1;
        }
    }
    decoder.flush().unwrap();
    for p in decoder.take_output() {
        for plane in &p.planes {
            out.write_all(plane).unwrap();
        }
        count += 1;
    }
    eprintln!("{count} frames");
}
