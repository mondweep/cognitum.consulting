//! Rerank-after-compression on real embeddings.
//! First stage: RaBitQ 1-bit symmetric scan (RabitqIndex) returns C candidates.
//! Second stage: no rerank (RaBitQ order), GnnDiffusion, GnnMincut, ExactL2.
//! Usage: rerank_eval DIR DIM   (DIR: base.f32, queries.f32, gt.i32 = top-10)
use ruvector_gnn_rerank::{Candidate, CandidateReranker, ExactL2Reranker, GnnDiffusionReranker, GnnMincutReranker, NoisyScoreReranker};
use ruvector_rabitq::{AnnIndex, RabitqIndex};
use rv_harness::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, dim) = (&args[1], args[2].parse::<usize>().unwrap());
    let base = read_f32(&format!("{dir}/base.f32"), dim);
    let q = read_f32(&format!("{dir}/queries.f32"), dim);
    let gt = read_i32(&format!("{dir}/gt.i32"), 10);
    let t = Instant::now();
    let mut idx = RabitqIndex::new(dim, 42);
    for (i, v) in base.iter().enumerate() { idx.add(i, v.clone()).unwrap(); }
    let build_s = t.elapsed().as_secs_f64();
    eprintln!("rabitq built {build_s:.1}s");
    let rerankers: Vec<(&str, Box<dyn CandidateReranker>)> = vec![
        ("none", Box::new(NoisyScoreReranker)),
        ("gnn_diffusion", Box::new(GnnDiffusionReranker::default())),
        ("gnn_mincut", Box::new(GnnMincutReranker::default())),
        ("exact_l2", Box::new(ExactL2Reranker)),
    ];
    let mut runs = vec![];
    for c in [10usize, 20, 50, 100, 200] {
        let mut stage1 = Vec::new();
        let mut cands_all = Vec::new();
        for qv in &q {
            let t = Instant::now();
            let r = idx.search(qv, c).unwrap();
            stage1.push(t.elapsed().as_secs_f64() * 1000.0);
            cands_all.push(r);
        }
        for (name, rr) in &rerankers {
            let (mut lat, mut rec) = (Vec::new(), 0.0);
            for (i, qv) in q.iter().enumerate() {
                let t = Instant::now();
                // Fetching full vectors is part of the rerank cost.
                let cands: Vec<Candidate> = cands_all[i].iter().map(|s| Candidate { id: s.id as u32, vector: base[s.id].clone(), noisy_score: -s.score }).collect();
                let out = rr.rerank(qv, &cands, 10).unwrap();
                lat.push(t.elapsed().as_secs_f64() * 1000.0);
                let ids: Vec<u32> = out.iter().map(|x| x.id).collect();
                rec += recall(&ids, &gt[i]);
            }
            let mut s1 = stage1.clone();
            runs.push(format!("{{\"candidates\":{c},\"reranker\":\"{name}\",\"recall10\":{:.4},\"stage1_p50_ms\":{:.3},\"rerank_p50_ms\":{:.3},\"rerank_p95_ms\":{:.3}}}",
                rec / q.len() as f64, pct(&mut s1, 50.0), pct(&mut lat, 50.0), pct(&mut lat, 95.0)));
            eprintln!("{}", runs.last().unwrap());
        }
    }
    println!("{{\"n\":{},\"dim\":{dim},\"nq\":{},\"rabitq_build_s\":{build_s:.2},\"rabitq_index_bytes\":{},\"rabitq_code_bytes\":{},\"full_vectors_bytes\":{},\"runs\":[{}]}}",
        base.len(), q.len(), idx.memory_bytes(), idx.codes_bytes(), base.len() * dim * 4, runs.join(","));
}
