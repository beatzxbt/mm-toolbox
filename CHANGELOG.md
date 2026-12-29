# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

## 1.0.1 (2026-12-28)

First stable production PyPI release (versioned `1.0.1` because an earlier `1.0.0` upload was yanked on PyPI in January 2026). Includes full production-readiness hardening across all modules, tests, static typing, packaging, and CI:

### Orderbook
- Reject `None` on Cython extension-type and required NumPy parameters in `AdvancedOrderbook` and `OrderbookLevels` with `TypeError` instead of out-of-bounds struct reads or silent empty-side overwrites.
- Track explicit initialization in `CoreAdvancedOrderbook` so depleted initialized books recover on subsequent deltas/BBOs, align fresh-book `consume_bbo` parity across backends, and guard uninitialized `Standard.Orderbook.consume_deltas` against accumulating phantom levels.
- Fix non-integer-reciprocal tick/lot precision (`0.9`, `0.3`, `0.45`, etc.) in `tick_to_price`, `price_from_ticks`/`size_from_lots`, and `_required_depth`; validate u64 overflow in `is_bbo_crossed` and `does_bbo_price_change`.
- Reject non-finite (`-inf`, `+inf`, `NaN`) metric sizes/impact bands, zero-anchor quote conversions, and subnormal `tick_size`/`lot_size` with infinite reciprocals; prevent `0.0 / 0.0` `NaN` on subnormal quote sizes.
- Validate monotonicity on subsequent multi-level snapshots/deltas under `UNKNOWN` sortedness, bounds-check `CyAdvancedOrderbook.get_bid`/`get_ask`, add capacity-doubling and C ladder guards, prevent `get_bids()`/`get_asks()` from mutating active NumPy export views, and align `Standard` mid/spread rounding with `price_from_ticks`.

### Ringbuffer & Shared Memory
- Fix `BytesRingBuffer`/`BytesRingBufferFast` `insert_batch` (`only_insert_unique=True` and non-unique) to pre-validate all items atomically, synchronize `_head`/`_tail`/`_size`, zero-initialize `_lengths`, prevent double-free on allocation failure, reject `None`/non-`bytes`, enforce `only_insert_unique` in `insert_char`, and release strong references on `consume()`/`clear()`.
- Fix `SIGSEGV` in `_contains_u64`/`_insert_u64` on `None`, rewrite `NumericRingBuffer.contains()` without fused-type mismatch crashes across all supported dtypes, and make `NumericRingBuffer.insert_batch` atomic.
- Fix multi-waiter `aconsume()` race, empty `peekleft()`/`peekright()` checks, `consume_all()` / `_insert_u64()` timestamps, and `GenericRingBuffer.contains()` exception resilience.
- Retry transient overwrite tears in SHM `shm_snapshot_begin`/`shm_message_count`/`_snapshot`/`_full` and CAS races in `consume_all()`/`consume_all_into()`/`clear()`, bounding drain operations to the initial `write_pos` window.
- Release the GIL during `consume_into()` spin waits, add `noexcept nogil` across SHM atomics/memory helpers (zero Cython compiler warnings), use C `getpid()` for fork/shutdown safety, widen `capacity_bytes` to `Py_ssize_t`, claim creator lease before publishing magic, fix `ShmMpscConsumer.peekright()` shard ordering, expose `ring_capacity`, and fix all ringbuffer `.pyi` stubs and `protocol.py` assignability.

### WebSocket
- Close late-negotiated listeners when `WsConnection.new()` is cancelled mid-handshake to prevent orphaned connections, transports, and `_latency_loop` tasks.
- Enforce RFC 6455 §5.4 fragmentation state and multi-fragment `max_frame_size` enforcement (`WSProtocolError`) instead of delivering truncated or stray continuation fragments.
- Stop `WsPool` async iteration when `auto_reconnect=False` and all connections drop; use collision-free monotonic `conn_id`s; retain at least one live socket during degraded-pool eviction; isolate per-transport `pause_reading()`/`resume_reading()` errors.
- Widen `WsConnection.get_seq_id()` to 64-bit `i64`, close failed `on_connect` sockets immediately, harden `WsPool` concurrent `__aenter__`/`close()` task lifecycle and monotonic eviction clock, await `WsSingle.start()` tasks on in-callback close, reject async/keyword-only `on_message` callbacks, send RFC 6455 close replies, and fix `connection.pyi`.

### Logging
- Support worker-before-master SHM startup cleanly, isolate non-UTF-8 bytes in `format_log()` (`errors="replace"`), format `timestamp_ns == 0` as Unix epoch, and use actual attached SHM shard capacity in `WorkerLogger`.
- Fix standard `BaseLogHandler.close()` startup TOCTOU race, `remaining == 0` timeout accounting, idle close latency, and `FileLogHandler` direct UTF-8 append without truncation races.
- Prevent `close()` self-deadlock from `_on_error`, break daemon-thread GC cycles with weakref finalizers, guard cross-thread `WorkerLogger.shutdown()`, synchronize direct logging and concurrent `shutdown()`, and mark `MasterLogger` stopped if consumer attachment fails.
- Honor Telegram 429 `parameters.retry_after`, normalize naive asctime HTTP-dates to UTC, redact Discord/Telegram tokens from errors, validate Telegram credentials and `LoggerConfig` format/level types, reject `None` payloads, and replace unaligned pointer dereferences in `BinaryWriter` with `memcpy`.

### Candles & Moving Averages
- Preserve exact `int` timestamps in `Candle.open_time_ms`/`close_time_ms` (restoring `msgspec` round-trip) and exact integer stale-trade comparisons above `2**53`.
- Fix spurious `ValueError` on nearly-full partial candles in `VolumeCandles`/`MultiCandles` and on non-binary intervals in `TimeCandles` (plus `+inf` overflow rejection); make `initialize()` and `process_trade()` error handling atomic; preserve closed candles across post-`set_result` async waiter cancellation; guard VWAP and `PriceCandles` overflow.
- Add amortized-O(1) periodic resynchronization with Neumaier summation and overflow recovery to `SimpleMovingAverage` and `WeightedMovingAverage`; prevent `TimeExponentialMovingAverage` backward clock rewinds and signed `int64_t` overflow UB; raise `NotImplementedError` on abstract `MovingAverage` methods and align `new_val` parameter names.

### Rate Limiter, Rounding, Time, Weights, & Filter
- Re-validate `RateLimiterConfig` and nested configs in `RateLimiter.__cinit__` (preventing C divide-by-zero and OOB writes on mutated configs), widen factory capacities to 64-bit, propagate clock errors, and fix `result.pyi`.
- Preserve exact IEEE-754 grid points across all supported exponents `[-308, 308]` in `Rounder`, support read-only NumPy arrays (`const double[:]`), reject `None` with `TypeError`, canonicalize `-0.0`, and fix `rounder.pyi`.
- Fix `c_time_iso8601` `.1000Z` carry rounding and `+1.0s` FP/integer boundary jumps, normalize negative fast-path remainders, and treat naive `iso8601_to_unix` datetimes as UTC.
- Enforce strict integer `window`/`num` validation across all weight generators and stabilize/validate `geometric_weights` for all `r`; fix `DataBoundsFilter.check_and_update(0.0)` initialization and subnormal threshold underflow.

### Build, Packaging, CI, Examples, Benchmarks, & Tests
- Fix `UV_NO_SYNC=1` / `--group build` across CI workflows and `Makefile`, add `master` branch CI triggers, pin `cibuildwheel` in `uv tool run --from`, add macOS C tests and full wheel matrix/`py.typed`/native-extension release artifact validation, tighten `pyproject.toml` package discovery, and switch Dependabot to `uv`.
- Fix SHM SPSC 8-byte alignment capacity calculation, MPSC producer leak, WebSocket local benchmark port/accounting, orderbook `--operations 100000` sentinel, unsafe POSIX signal handlers in `examples/shm_mpsc_pipeline.py`, and off-by-one candle logging in `examples/binance_stream.py`.
- Replace sham/tautological/permanently-skipped tests, expose dead Cython tests, fix C/Python test resource leaks, expand strict `make typecheck` across the entire repository (`src/`, `tests/`, `examples/`, `benchmarks/`, `scripts/`), and add comprehensive regression and sanitizer coverage.

## 1.0.0b11 (2026-11-25, unpublished candidate)

- Share candle trade validation and stale-input acceptance across candle types, preserve equal timestamps, reset trigger state during replay, and provide consistent retained-history indexing and iteration.
- Validate moving-average inputs before mutation, reset aggregation/history/clock state consistently, and avoid allocating output history in fast mode. Cover streaming, projection, reinitialization and exact clock boundaries with independent expectations.
- Share remote logging delivery, retry and rate-limit policies across both logging stacks. Reuse HTTP sessions and file handles, bound pending delivery and shutdown, use monotonic flush deadlines, and retain explicit loss/error accounting.
- Apply one rate-limiter burst policy across capacity, sub-bucket and threshold limits. Keep the burst budget for the whole window, preserve forced-use accounting, and test exact refill boundaries with a controlled native clock.
- Compare the standard orderbook and both advanced APIs with one independent dictionary reference after every operation. Add named snapshot, delta, BBO, capacity, calculation, numeric and stream scenarios, deterministic generated traces, a recorded-feed replay and a dedicated extended CI workload. Consolidate duplicated behavior tests while retaining focused ingestion, ownership and native memory tests.
- Apply completed delta batches and crossing cleanup before capacity truncation, recover depleted sides, and reject ambiguous zero-size BBOs atomically. Preserve valid retained tails across the small/bulk batch boundary. Align crossing helpers on strict crossing; touching equality is not crossed.
- Keep exact large normalized units unchanged, reject unsafe unsigned conversions, avoid midpoint/quantity overflow, and correct fractional execution-impact and tick-boundary calculations. Compute floored weighted midpoints with exact bounded integer arithmetic, including skewed quantities near the unsigned limit. Standard books retain owned copies of mutable ingestion values.
- Floor genuine fractional ticks/lots using directed grid comparisons rather than a magnitude-dependent epsilon. Cache canonical decimal reciprocals, calculate inclusive impact bands with exact integer ratios, and measure execution impact in ticks before converting to prices. Compare the standard book's stored ticks/lots directly in the shared numeric scenarios.
- Check execution depth with integer lot counts, including totals above unsigned-64 capacity, so a real shortfall is never forgiven as a floating-point remainder. Keep fractional fills for execution VWAP and return positive infinity for unfillable requests.
- Publish collector events through one depth-aware sequence gate. Hold future BBOs within explicit bounds, let covering depth win equal IDs, discard stale quotes, and propagate stream failures even at the capture limit. Include a compact recorded fixture in source distributions.
- Apply advanced-orderbook BBO prices across all obsolete top levels, including multi-level jumps and quotes outside retained depth. Refresh the quoted quantity and order count when its price already exists, and preserve valid deeper levels without allocation or locks.
- Fix the advanced logging benchmark's shared transport capacity at an explicit 64 MiB for both the master and workers, and include that setting in its report.
- Start both orderbook collector feeds before fetching a snapshot, buffer updates with bounded backpressure, validate the snapshot bridge and subsequent depth sequence, and publish only complete captures. Use routed public endpoints and propagate startup, stream and timeout failures. Orderbook benchmark drivers now fail clearly when their input capture is missing.
- Bound WebSocket wrapper receive queues by message count and retained payload bytes, with shared pool backpressure that accounts for frames already read by the parser. Default limits are 4,096 messages and 16 MiB; consumed slots release their payload references.
- Wake WebSocket readers directly on data or close, preserving queued single-client data and isolating readers across pool restarts.
- Explicitly select verified standard asyncio transports; avoid the optional aiofastnet TLS fallback defect when paused reads resume. Certificate and hostname verification remain enabled.
- Correlate internal PING/PONG probes, preserve their readable-time deadline across short pauses, and service ready I/O before confirming expiry. Keep observed latency samples fresh under backpressure and include heartbeat state in timeout diagnostics.
- Subscribe the Binance examples only after every transport opens, validate subscription acknowledgements before publishing readiness, and handle late pool acknowledgements. Preserve raw trade event semantics.
- Add an inbound WebSocket benchmark with an independent source process, exact receive/deduplication accounting, and strict no-loss paced/startup/post-idle scenarios.
- Retain exact WebSocket receive-overwrite totals across startup, reconnects, retired connections and close; sample overload diagnostics at powers of two. The concrete single/pool getters are additive and the public client protocol is unchanged.
- Stop market-data examples on lost continuity, disconnects or rejected SHM writes; propagate processing and child failures, and follow Binance futures snapshot/`pu` sequencing. Rebuild the whole example after a failure.
- Expose cumulative worker-logger transport counters after shutdown, report startup loss at the master, and reject benchmark runs with worker/shutdown errors or unexplained missing deliveries. Intentional overwrite stress remains explicitly counted.
- Repair example and benchmark API calls, accounting, workload labels, bounded cleanup and input filtering; record the measured workloads in the relevant module README files.
- Move release-named test collections into ordinary component suites, share replay helpers, make shutdown checks deterministic and extend extreme power-of-ten rounding boundaries. Preserve native and cross-backend contracts in source and installed-wheel tests.
- Rebuild the library and any dependent Cython extensions together when upgrading this candidate; native layouts have changed.
- Include native test typing stubs in source distributions so the typed component suites remain complete outside the Git checkout.

## 1.0.0b10 (2026-10-25, unpublished candidate)

- Validate live orderbook replay against an exact decimal reference so floating-point representation does not turn valid prices or one-lot quantities into incorrect reference ticks.
- Check logging shutdown's shared deadline deterministically instead of relying on a tight elapsed-time threshold on shared CI runners.
- Require patched IDNA and multidict handling at runtime; update setuptools and the release-tooling dependency floors for known security fixes.
- Preserve the unpublished b9 candidate tag and publish the corrected validation sources under a new version.

## 1.0.0b9 (2026-10-24, unpublished candidate)

### Release hardening
- Link native orderbook test extensions with their C implementations on Linux and remove the generated C test executable from version control.
- Align picows build/runtime versions to prevent Cython object-layout mismatches; update the compiler and native dependencies for Python 3.15.
- Validate tagged release commits and distribution metadata before publishing; build wheels in native platform/Python jobs.
- Support standard GIL-enabled CPython 3.15 in validation and Linux/macOS wheel builds.
- Preserve lock-free overwrite-oldest SHM queues with atomic word copies, CAS retirement, exact overwrite counts, and exclusive producer leases. Format 2 rejects old mappings; recreate mappings after stopping all users. Large payload copying has a throughput cost.
- Hide unsafe raw-pointer byte insertion from Python and reject invalid native lengths.
- Make WebSocket sends fail explicitly when disconnected, require complete pool startup, recover missing connections, terminate single-client reconnect work on close, and count receive overwrites. Missing PONGs close the connection.
- Fix candle replay boundaries, stale-trade checks, queued async delivery, and progress/conservation for tiny volume thresholds.
- Use a precise monotonic clock for time EMA updates and one deterministic warm-up clock origin. Guard limiter overflow, signed filters, zero-alpha normalized weights, and negative ISO timestamps.
- Restrict rounding to positive finite powers of ten with directional grid correction and an explicit precision limit.
- Normalize duplicate orderbook ticks with last-entry-wins semantics, make rejected snapshots transactional, align crossed-book cleanup, and compute execution VWAP using partial fills.
- Make standard remote logging safe in async applications, check HTTP status and bounded retries, honor Retry-After, bound shutdown, append existing files, and report bounded queue/batch loss.
- Build and require all native test extensions in CI and installed-wheel tests. Gate releases on shared validation, include native test sources and py.typed, and scope cache cleanup to repository directories.

### Orderbook
- Centralize advanced orderbook raw-value normalization; cleans up the raw-entry API and adds crossed-BBO validation.

### Benchmarks
- Rename SPSC SHM benchmark file to `benchmark_shm_spsc.py` and tune MPSC benchmark parameters.
- Rename the advanced orderbook benchmark to match its public class.

## 1.0.0b8 (Unreleased)

## 1.0.0b7 (2026-05-12)

### Orderbook
- Lower minimum levels from 64 to 4.
- Optimize hot paths with local variable binding and eliminate nested calls.
- Implement incremental delta maintenance and BBO caching.
- Fix P0 core bugs: BBO worse-price handling, delta bid loop, u64 overflow.
- Fix heap buffer overflow in `consume_deltas`.
- Fix `PyOrderbookLevel.from_struct()` missing `__cinit__` arguments.
- Guard double-to-uint64 conversions against non-finite and negative values.
- Reorganize tests into 3-tier architecture and fix weak/zero assertions.

### Candles
- Fix critical bugs and improve performance.

### Time
- Harden C time module: fix thread safety, remove malloc, add `nogil`, buffer hardening.

### Utilities
- Replace Decimal with pure C implementation for `_rounding_factor`.

### SHM / Ringbuffer
- Fix SPSC ringbuffer bugs and improve performance.
- Split monolithic `core.pyx` into `_shm/spsc/mpsc` modules.
- Add `consume_into`/`consume_all_into` for SHM ringbuffers.
- Remove ZMQ IPC ringbuffer and `zmq` dependency.
- Add ringbuffer protocols; standardize `insert`/`insert_batch` to return `bool`.
- Remove packed operations from SHM ringbuffers.
- Unify monolithic and split ringbuffer APIs.
- Remove `overwrite_latest`; add `insert_char`/`consume_into` to bytes ringbuffers.
- Add allocation overflow checks in `BytesRingBufferFast` constructor.
- Validate message lengths in consumer path to prevent out-of-bounds access.
- Harden shared-memory file creation with `O_EXCL`, `O_NOFOLLOW`, and `fstat` validation.
- Remove `insert_char` from public Python API to prevent out-of-bounds reads.

### Logging
- Finalize advanced logging system.
- Redesign standard logger as single-threaded sync logger.
- Fix `.shm/` artifact buildup in tests by using `tmp_path` for IPC fixtures.
- Create fresh HTTP sessions per push and randomize default SHM path.
- Prevent u32 overflow in binary protocol buffer capacity calculations.

### Websocket
- Remove `WsConnectionState`; add direct accessors and tests.
- Fold `_safe` methods into dispatch; eliminate duplicate state checks.
- Remove redundant state checks from public send methods.
- Remove thread-safety dispatch; assume single-threaded callers.
- Increase default ping interval to 1s; use fast EMA for latency tracking.
- Replace `get_type_hints` with safe annotation inspection to prevent code execution.
- Add local server benchmarks for `WsSingle` and `WsPool`.
- Remove live Binance benchmark in favor of local server benchmarks.
- Simplify benchmark CLI to symbols and stream-kinds only.

### Moving Average
- Refactor API, fix ringbuffer compatibility, add tests and protocol.
- Align TEMA `pxd` declarations with `pyx` implementation.

### Rate Limiter
- Simplify design and fix correctness issues.

### Benchmarks
- Add MPSC, candles, moving average, rate limiter, and rounding benchmarks.
- Migrate websocket benchmarks to core `BenchmarkReporter`.
- Eliminate all artifact leaks across IPC, SHM, and logging tests/benchmarks.

### Examples
- Add candle types, moving averages, and MPSC pipeline demos.
- Restore `binance_stream.py` with SPSC SHM ringbuffer.
- Fix `binance_stream.py` SPSC startup race condition.
- Repair `binance_stream.py` with multiple critical fixes.

### Build / CI
- Build macOS arm64-only wheels; ignore local wheel artifacts.
- Add Cython-aware coverage reporting; merge coverage targets into `test-coverage`.

---

## 1.0.0b5 (2026-02-19)

### Orderbook
- Use touch-anchored terminal impact in standard book.
- Align advanced book impact and depth with touch.
- Optimize standard orderbook delta application and precision handling.
- Optimize tick bookkeeping and add depth accessors.
- Add live Binance validation test for standard orderbook.

### Ringbuffer
- Use bitmask indexing in hot accessors for better performance.

### Websocket
- Improve frame handling and latency tracking.
- Refactor hash-history naming and live tests.
- Add live Binance benchmark suite.

### Candles
- Add optional trade payload storage.

### Moving Average / Weights
- Streamline moving average and EMA computations.
- Optimize geometric_weights generation.

### Time / Utilities
- Optimize ISO8601 C-string decode path.

### Logging
- Reduce advanced logger serialization overhead.

### Benchmarks
- Migrate orderbook benchmarks to shared core runner/reporting.
- Refactor ringbuffer numeric benchmark onto core framework.
- Improve ringbuffer IPC/SHM benchmark methodology and reporting.

### Documentation
- Note parser modules are introduced in v1.1.
- Add performance optimization implementation plan.
- Standardize linux wheel output directory to `dist/`.
- Update project metadata and remove stale notes file.

---

## 1.0.0b4 (2026-02-11)

### Orderbook
- Fix duplicate snapshot ticks in standard orderbook.

---

## 1.0.0b2 (2026-02-10)

### Orderbook
- Bind orderbook structs to C typedef headers.
- Fix orderbook correctness bugs.

### Ringbuffer
- Switch generic and numeric consume methods to FIFO semantics.
- Switch bytes consume semantics to FIFO.
- Fix SHM header Cython type declaration.
- Harden shared ringbuffer SHM attach and packed inserts.

### Websocket
- Preserve websocket callback message order.
- Fix websocket-related bugs.

### Candles
- Expose latest candle for Python-level consumers.
- Fix candles correctness bugs.

### Moving Average
- Fix moving-average correctness bugs.

### Logging
- Address rounding and standard logger bugs.

### Build / CI
- Use setuptools backend for native wheels.
- Add cibuildwheel test timeout guard.
- Relax Linux pointer-type warning to unblock wheel builds.
- Remove Windows from wheel build targets.
- Drop Linux before-all package-manager bootstrap.
- Enforce Linux/macOS-only wheel release targets.

### Documentation
- Adapt `WsSingle` and ringbuffer docs to FIFO consume semantics.
- Update beta release metadata and docs.

---

## 1.0.0b1 (2026-02-09)

### Moving Average
- Add moving average base helpers.

### Candles
- **Breaking**: Rename candle VWAP field.

### Logging / Rate Limiter
- Improve handler error handling.
- Tighten rate limiter behavior and documentation.

### Ringbuffer
- Improve pyi type generics.

### Websocket
- Improve error handling in single-connection client (`single.py`).
- Stabilize websocket test suite.

### Build / CI
- Publish Linux + macOS wheels; drop native CPU flag.
- Update macOS deployment target to 11.0.
- Merge building instructions into contributing guide.

---

## 1.0.0b (2026-01-10)

### Orderbook
- **Breaking**: Swap parameter order in `consume_*` functions (asks before bids).
- Fix advanced orderbook delta batch deletions.
- Always compute ticks/lots for advanced and standard orderbooks; removed optional input flags.
- Ignore deltas that would wipe the opposite side without replacement levels.
- Treat snapshots as full replacements for both ladders.
- Rename `update_bbo` to `consume_bbo` to align naming.
- Make C helper tick/lot conversions resilient to floating-point edge cases.
- Skip zero-lot insertions at the BBO to avoid phantom levels.
- Validate numpy ingestion arrays for length mismatches.
- Fix `OrderbookLevels.from_list` to default `norders` to 1 when omitted.
- Consolidate orderbook tests and expand edge-case coverage (crossing deltas, delete+insert same delta, capacity roll-right).

### Ringbuffer
- Add shared-memory ringbuffer with C helpers and Python bindings.
- Fix SHM header validation and producer cache sync.
- Remove silent overflow truncation in fast bytes ringbuffer inserts.
- Add coverage for oversized fast ringbuffer insertions.
- Refactor bytes/generic/numeric backends.

### Logging
- Refactor standard logger/handlers and add standard logging tests.
- Add advanced logging system (initial).

### Misc / Filters / Limiter
- Reorganize filters into a package.
- Add limiter primitives and config.
- Validate `DataBoundsFilter` thresholds on initialization.
- Expose limiter `RateLimitState` in core and tighten Cython initialization paths.
- Add filter/limiter test coverage for configuration validation, thresholds, burst policy, and refill timing.

### Moving Average
- Remove unused base-class hooks from moving average implementations.

### Time
- Fix ISO8601 roundtrip math.

### Parsers
- Introduce fast JSON/Binance parser modules.

### Benchmarks
- Add benchmark framework (orderbook/ringbuffer) and sample datasets.

### Documentation
- Add beta install instructions.
- Add module README documentation.
- Add a candles component overview and consolidate logging docs under `logging/`.
- Update release notes and contributing make targets.

### Build / CI
- Update version to beta; update dependencies.
- Add `clean-caches` Makefile target for pytest/ruff cache cleanup.
- Fix workflow targets to match Makefile commands.
- Reorder CI steps to build extensions before running tests.
- Upgrade artifact actions from v3 to v4.
