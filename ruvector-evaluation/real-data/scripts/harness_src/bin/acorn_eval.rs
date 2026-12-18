//! ACORN filtered search on real embeddings.
//! Usage: acorn_eval DIR DIM
//! DIR holds base.f32, queries.f32, attrs.u8 (0..99 per row), qattrs.u8,
//! gt_s1.i32 and gt_s10.i32 (exact top-10 ids for the 1% and 10% filters).
//! Filter 1%: attrs[id] == qattr. Filter 10%: attrs[id] / 10 == qattr / 10.
//! Prints one JSON object.
use ruvector_acorn::{AcornIndex1, AcornIndexGamma, FilteredIndex, FlatFilteredIndex};
use rv_harness::*;
use std::time::Instant;

fn run(idx: &dyn FilteredIndex, q: &[Vec<f32>], qa: &[u8], a: &[u8], gt: &[Vec<i32>], sel: u32) -> String {
    let (mut lat, mut rec, mut short) = (Vec::new(), 0.0, 0);
    for (i, qv) in q.iter().enumerate() {
        let target = qa[i] as u32;
        let pred = |id: u32| { let v = a[id as usize] as u32; if sel == 1 { v == target } else { v / 10 == target / 10 } };
        let t = Instant::now();
        let r = idx.search(qv, 10, &pred).unwrap();
        lat.push(t.elapsed().as_secs_f64() * 1000.0);
        let ids: Vec<u32> = r.iter().map(|x| x.0).collect();
        if ids.len() < 10 { short += 1; }
        rec += recall(&ids, &gt[i]);
    }
    let n = q.len() as f64;
    format!("{{\"recall10\":{:.4},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"short\":{}}}", rec / n, pct(&mut lat, 50.0), pct(&mut lat, 95.0), short)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, dim) = (&args[1], args[2].parse::<usize>().unwrap());
    let base = read_f32(&format!("{dir}/base.f32"), dim);
    let q = read_f32(&format!("{dir}/queries.f32"), dim);
    let a = read_u8(&format!("{dir}/attrs.u8"));
    let qa = read_u8(&format!("{dir}/qattrs.u8"));
    let gt1 = read_i32(&format!("{dir}/gt_s1.i32"), 10);
    let gt10 = read_i32(&format!("{dir}/gt_s10.i32"), 10);
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or("all".into());
    let mut out = vec![format!("\"n\":{},\"dim\":{},\"nq\":{},\"build_threads\":\"{}\"", base.len(), dim, q.len(), threads)];

    let t = Instant::now();
    let flat = FlatFilteredIndex::build(base.clone()).unwrap();
    out.push(format!("\"flat\":{{\"build_s\":{:.2},\"mem_bytes\":{},\"s1\":{},\"s10\":{}}}", t.elapsed().as_secs_f64(), flat.memory_bytes(),
        run(&flat, &q, &qa, &a, &gt1, 1), run(&flat, &q, &qa, &a, &gt10, 10)));
    drop(flat);
    eprintln!("flat done");

    let t = Instant::now();
    let mut a1 = AcornIndex1::build(base.clone()).unwrap();
    let b1 = t.elapsed().as_secs_f64();
    eprintln!("acorn1 built {b1:.1}s");
    let mut runs = vec![];
    for ef in [64usize, 128, 256, 512] {
        a1 = a1.with_ef(ef);
        runs.push(format!("{{\"ef\":{ef},\"s1\":{},\"s10\":{}}}", run(&a1, &q, &qa, &a, &gt1, 1), run(&a1, &q, &qa, &a, &gt10, 10)));
    }
    out.push(format!("\"acorn1\":{{\"build_s\":{b1:.2},\"mem_bytes\":{},\"runs\":[{}]}}", a1.memory_bytes(), runs.join(",")));
    drop(a1);

    let t = Instant::now();
    let mut ag = AcornIndexGamma::new_with_gamma(base, 2).unwrap();
    let bg = t.elapsed().as_secs_f64();
    eprintln!("acorn-gamma built {bg:.1}s");
    let mut runs = vec![];
    for ef in [64usize, 128, 256, 512] {
        ag = ag.with_ef(ef);
        runs.push(format!("{{\"ef\":{ef},\"s1\":{},\"s10\":{}}}", run(&ag, &q, &qa, &a, &gt1, 1), run(&ag, &q, &qa, &a, &gt10, 10)));
    }
    out.push(format!("\"acorn_gamma2\":{{\"build_s\":{bg:.2},\"mem_bytes\":{},\"runs\":[{}]}}", ag.memory_bytes(), runs.join(",")));
    out.push(format!("\"peak_rss_mb\":{:.0}", peak_rss_mb()));
    println!("{{{}}}", out.join(","));
}
