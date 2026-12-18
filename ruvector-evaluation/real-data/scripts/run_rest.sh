set -x
while ! grep -q RUN1M_DONE /tmp/run1m.log; do sleep 30; done
H=/root/work/harness/target/release; R=/root/work/results
$H/acorn_eval /root/data/rs100k 1536 > $R/acorn_100k.json 2> /tmp/acorn.err
$H/rerank_eval /root/data/rs100k 1536 > $R/rerank_100k.json 2> /tmp/rerank.err
cd /root/work/eval && python3 -I pg_filter_rerank.py /root/data/rs100k $R/pg_filter_rerank_100k.json
cd /root/work && NLTK_DATA=/root/work/nltk_data python3 -I eval/wordnet_embed.py /root/data/wn_mammals > /tmp/wn_m.log 2>&1
cp /root/data/wn_mammals/eval.json $R/wordnet_mammals_embedding_eval.json
cd /root/work/eval && python3 -I hierarchy.py /root/data/wn_mammals $R/hierarchy_mammals.json
cd /root/work && python3 -I scripts/wordnet_full_prep.py /root/data/wn_full 10 > /tmp/wn_full.log 2>&1
cp /root/data/wn_full/eval.json $R/wordnet_full_embedding_eval.json
cd /root/work/eval && ROOT=entity.n.01 python3 -I hierarchy_full.py /root/data/wn_full $R/hierarchy_full_nouns.json
echo REST_DONE
