//! Shared helpers: raw little-endian file readers and latency stats.
use std::fs;
pub fn read_f32(path: &str, dim: usize) -> Vec<Vec<f32>> {
    let b = fs::read(path).expect(path);
    let all: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    all.chunks_exact(dim).map(|r| r.to_vec()).collect()
}
pub fn read_i32(path: &str, cols: usize) -> Vec<Vec<i32>> {
    let b = fs::read(path).expect(path);
    let all: Vec<i32> = b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    all.chunks_exact(cols).map(|r| r.to_vec()).collect()
}
pub fn read_u8(path: &str) -> Vec<u8> { fs::read(path).expect(path) }
pub fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;
    v[i]
}
pub fn recall(got: &[u32], truth: &[i32]) -> f64 {
    let k = truth.len();
    got.iter().filter(|g| truth.contains(&(**g as i32))).count() as f64 / k as f64
}
pub fn peak_rss_mb() -> f64 {
    let s = fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with("VmHWM")).and_then(|l| l.split_whitespace().nth(1))
        .and_then(|x| x.parse::<f64>().ok()).map(|kb| kb / 1024.0).unwrap_or(0.0)
}
