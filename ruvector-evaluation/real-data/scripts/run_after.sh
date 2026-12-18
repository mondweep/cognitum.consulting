set -x
while ! grep -q REST_DONE /tmp/run_rest.log; do sleep 30; done
R=/root/work/results
cd /root/work/eval && python3 -I pg_filter_fix.py /root/data/rs100k $R/pg_filter_fix_100k.json
/root/work/harness/target/release/acorn_sanity /root/data/rs100k 1536 20000 > $R/acorn_sanity_20k.json
cd /root/work/ruvector && RUSTFLAGS="-C target-cpu=native" cargo run --release -p ruvector-acorn --bin acorn-demo > $R/acorn_crate_demo.txt 2>/tmp/demo.err
echo AFTER_DONE
