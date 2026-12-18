set -x
cd /root/work
python3 -I scripts/prep_dbpedia.py /root/data/dbpedia /root/data/db1m 990000 500 || exit 1
rm -f /root/data/dbpedia/*.parquet
cd eval
python3 -I bench.py pgv /root/data/db1m /root/work/results/dbpedia1m_pgv.json
python3 -I pgv_filtered_hnsw.py /root/data/db1m /root/work/results/dbpedia1m_pgv_filtered_hnsw.json
psql -h /tmp -p 5499 -U postgres -d pgv -c "drop table items"
python3 -I bench.py ruv /root/data/db1m /root/work/results/dbpedia1m_ruv.json
echo RUN1M_DONE
