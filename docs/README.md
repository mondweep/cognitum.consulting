# Browser demo: watch the agent learn

Live companion to Chapters 9 and 10 of the ruVector self-learning study (ruvector-evaluation/self-learning).
Serve this folder (python3 -m http.server) or enable GitHub Pages from this folder, then open index.html.

- Chapter 9 runs racing/sim.mjs (copied as sim.js) and the agent from racing/run.mjs in a Web Worker, against four memory stores (mem.js).
- Chapter 10 runs highway-env in Pyodide (drive-worker.js) and replays drives recorded with highway/record-all.sh (data/replay).
- wheels/ holds the official, unchanged wheels from PyPI. sha256:

    1654f4f18e416447210a63c5c25a135d65a292156aa5fa519dfa4baf7726dddb  wheels/cloudpickle-3.1.3-py3-none-any.whl
    f84839188efa1ce5bb361c2a84881b2dc2c0d0d7fb661ff00421820170930935  wheels/farama_notifications-0.0.6-py3-none-any.whl
    1cb947c59e7c72d8eabb2c2274c00cd20948e69f8452a9ef4092223be24fdf0e  wheels/gymnasium-1.4.0-py3-none-any.whl
    d26c6d13a0397e0d5906f5730ba1696e4327cff177f2c2e57b446cfba5671651  wheels/highway_env-1.12.2-py3-none-any.whl
    481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8  wheels/typing_extensions-4.16.0-py3-none-any.whl
