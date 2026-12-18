//! Sanity check for ACORN on a subset of the real data: compare to exact
//! (FlatFilteredIndex) with (a) no filter, (b) the crate demo's contiguous-id
//! predicate (id < 10% of n), (c) a random 10% attribute filter.
//! Usage: acorn_sanity DIR DIM N
use ruvector_acorn::{AcornIndex1, FilteredIndex, FlatFilteredIndex};
use rv_harness::*;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, dim, n) = (&a[1], a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap());
    let mut base = read_f32(&format!("{dir}/base.f32"), dim); base.truncate(n);
    let q = read_f32(&format!("{dir}/queries.f32"), dim);
    let attrs = read_u8(&format!("{dir}/attrs.u8")); let qa = read_u8(&format!("{dir}/qattrs.u8"));
    let flat = FlatFilteredIndex::build(base.clone()).unwrap();
    let t = Instant::now(); let mut idx = AcornIndex1::build(base).unwrap(); let bs = t.elapsed().as_secs_f64();
    let mut out = vec![format!("\"n\":{n},\"acorn1_build_s\":{bs:.1}")];
    for ef in [64usize, 256, 1024] {
        idx = idx.with_ef(ef);
        for (name, kind) in [("none", 0), ("contiguous_ids_10pct", 1), ("random_attr_10pct", 2)] {
            let mut rec = 0.0;
            for (i, qv) in q.iter().enumerate() {
                let t10 = qa[i] as u32 / 10; let lim = (n / 10) as u32;
                let pred = |id: u32| match kind { 0 => true, 1 => id < lim, _ => attrs[id as usize] as u32 / 10 == t10 };
                let truth: Vec<i32> = flat.search(qv, 10, &pred).unwrap().iter().map(|x| x.0 as i32).collect();
                let got: Vec<u32> = idx.search(qv, 10, &pred).unwrap().iter().map(|x| x.0).collect();
                rec += recall(&got, &truth);
            }
            out.push(format!("\"ef{ef}_{name}\":{:.4}", rec / q.len() as f64));
        }
    }
    println!("{{{}}}", out.join(","));
}
