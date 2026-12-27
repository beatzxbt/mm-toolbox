# WebSocket

WebSocket connection management built on PicoWs with byte ring buffers and
latency tracking.

Connections explicitly use the event loop's standard asyncio TCP/TLS transport.
Picows's optional aiofastnet backend is not auto-selected: its locked TLS fallback
engine can raise callback errors when paused reads resume. Backend selection does
not retry a connection or replay writes. Secure connections retain Picows's normal
certificate and hostname verification defaults.

## Core components

- `WsConnection`: low-level connection wrapper with ping/pong latency tracking.
- `WsSingle`: convenience wrapper for a single connection.
- `WsPool`: manages multiple connections and selects the fastest for sends.
- `ConnectionState`: connection state enum (`DISCONNECTED`, `CONNECTING`, `CONNECTED`).

## Architecture overview

Connections ingest frames, push text messages into a ring buffer, and expose
bytes via async iteration or callbacks.

```
┌──────────────┐
│ WSS Endpoint │
└──────┬───────┘
       │ frames
       ▼
┌──────────────────────┐
│ WsConnection         │
│ ping/pong tracker    │
│ latency EMA (ms)     │
└──────┬───────────────┘
       │ TEXT frames -> bytes
       ▼
┌──────────────────────┐
│ BytesRingBuffer      │
└──────┬───────────────┘
       │ async consume
       ▼
     ┌───────────────────────────┬───────────────────────────┐
     │                           │                           │
     ▼                           ▼                           ▼
┌──────────────────┐    ┌──────────────────┐       ┌──────────────────┐
│ WsSingle         │    │ WsPool           │       │ Latency Tracker  │
│ one connection   │    │ many connections │       │ per connection   │
│ no hash filter   │    │ hash-history filter│     │ choose fastest   │
└──────────────────┘    └──────────────────┘       └──────────────────┘
```

Pool connections share a payload ring buffer and apply duplicate filtering
through a separate bounded hash-history window (`xxhash64`). This keeps hash
state independent from payload consumption, so duplicates are suppressed even
if the first copy has already been consumed by downstream code.

## Configuration

```python
from mm_toolbox.websocket import WsConnectionConfig

config = WsConnectionConfig.default(
    wss_url="wss://fstream.binance.com/ws/btcusdt@bookTicker",
    on_connect=[b'{"method":"SUBSCRIBE","params":["btcusdt@bookTicker"],"id":1}'],
    auto_reconnect=True,
    max_frame_size=1_048_576,
    latency_ping_interval_ms=1000,
    receive_buffer_capacity=4096,
    receive_buffer_max_bytes=16 * 1024 * 1024,
)
```

- `max_frame_size`: maximum allowed frame size in bytes (default 1 MB).
- `latency_ping_interval_ms`: interval between internal latency pings in milliseconds (default 1000).
- `receive_buffer_capacity`: maximum queued messages in a wrapper, rounded up to
  a power of two (default 4096; positive 32-bit integer).
- `receive_buffer_max_bytes`: maximum queued payload bytes in a wrapper (default
  16 MiB; integer between `max_frame_size` and `sys.maxsize`). A pool shares both
  limits across all its sockets. Slot references, Python object overhead, the
  current fragmented message and Picows's parser storage are additional memory.
  Low-level `WsConnection` callers still supply and own their ring buffer.

## Quick start

### Single connection

```python
import asyncio
import msgspec
from mm_toolbox.websocket import WsSingle, WsConnectionConfig

def on_message(msg: bytes) -> None:
    print(msgspec.json.decode(msg))

async def main() -> None:
    config = WsConnectionConfig.default(
        wss_url="wss://fstream.binance.com/ws/btcusdt@bookTicker"
    )
    ws = WsSingle(config, on_message=on_message)
    await ws.start()

asyncio.run(main())
```

### Connection pool

`WsPool` is async-iterator-driven (`async for msg in pool:`). It accepts an
optional `on_message` argument for API compatibility (validated on construction),
but does not invoke `on_message` automatically.

```python
import asyncio
import msgspec
from mm_toolbox.websocket import WsPool, WsConnectionConfig, WsPoolConfig

def handle_message(msg: bytes) -> None:
    print(msgspec.json.decode(msg))

async def main() -> None:
    config = WsConnectionConfig.default(
        wss_url="wss://fstream.binance.com/ws/btcusdt@bookTicker"
    )
    pool_config = WsPoolConfig.default()
    pool = await WsPool.new(config, pool_config=pool_config)

    async with pool:
        async for msg in pool:
            handle_message(msg)

asyncio.run(main())
```

## When to use which

- `WsSingle` is best when you only need one connection and want a simple
  callback or async-iterator interface.
- `WsPool` is best when you want latency hedging, multiple subscriptions,
  or faster sends by routing through the lowest-latency connection. Sends default
  to the fastest connection; broadcast to all connections is also available.

## Behavior notes

- `wss_url` must start with `ws://` or `wss://`.
- Callbacks must be synchronous callables accepting a single positional `bytes`
  argument annotated as `bytes` (async functions and keyword-only signatures are
  rejected). `WsSingle.start()` dispatches messages to `on_message`; `WsPool` is
  async-iterator-driven and validates `on_message` for API compatibility only.
- Complete TEXT and BINARY messages are inserted into the ring buffer.
- Pool startup is all-or-nothing: every configured socket must be live before
  entry succeeds. A failed open cancels pending opens, closes successful opens,
  and raises RuntimeError with the connection error as its cause.
- After successful startup, `auto_reconnect=True` restores missing sockets,
  including after a complete outage. At most one retry task runs per missing
  socket, with exponential backoff from 1 to 30 seconds. With reconnect disabled,
  lost sockets stay disconnected and periodic eviction is disabled.
- Pool state is `CONNECTING` during startup or a complete reconnecting outage,
  `CONNECTED` while any successfully started socket is live, and `DISCONNECTED`
  after close or a complete outage with reconnect disabled.
- The fastest socket is checked again before sending. Disconnected payload sends
  raise `RuntimeError`; transport errors propagate. Sends are never automatically
  retried because a failed write may already have reached the peer. A successful
  send only establishes transport acceptance, not application acknowledgement.
- `WsSingle.start()` retries initial failures when reconnect is enabled. Context
  entry makes one initial attempt and raises promptly on failure; after entry,
  both callback and iterator sessions monitor disconnects for recovery.
- `WsSingle.close()` is permanent and idempotent. It cancels connection, reconnect,
  and callback work, and wakes idle readers. Iteration drains already buffered
  messages before raising `StopAsyncIteration`. Create a new single client for a
  new session. Context exit also waits for owned tasks to terminate.
- An internal PING carries a namespaced sequence payload. Only its matching PONG
  acknowledges that probe; empty, unrelated manual or stale PONGs cannot clear it.
  Missing acknowledgement for three ping intervals of readable time disconnects
  the socket so configured recovery can replace a half-open connection.
- Native cumulative pause duration excludes only time when this client deliberately
  stopped reading. Brief pause/resume cycles do not reset an outstanding probe or
  grant a fresh deadline. At expiry, a zero-delay timer allows a selector/I/O turn
  before rechecking the identical probe, avoiding closure ahead of an already
  readable PONG. Cancellation or close during that check ends the owned work.
- Matching PONGs keep latency samples fresh, including under burst pressure.
  Reported RTT includes application backpressure and event-loop scheduling; it is
  not a pure network measurement. Timeout diagnostics include wall/readable probe
  age, last PONG and buffer data age, queue/read state, loop lag and control-frame
  counters. Buffer data age is shared across sockets in a pool.
- Pool eviction periodically replaces slower connections based on latency.
- Wrapper receive buffers retain the newest messages within both configured
  limits. Overload discards the oldest payloads; one incoming message may evict
  several older messages to fit the byte limit. Consumed slots release their
  payload references. General-purpose ringbuffer overwrite behavior is unchanged.
- Wrapper sockets pause reading under queue pressure and resume once both count
  and payload bytes drain to one quarter of their bounds. The high watermarks
  are three quarters of the bounds (byte watermark rounded up). All pool sockets
  share this flow control, including sockets that finish opening while paused.
  Retired sockets unregister from it.
- Picows delivers all complete frames in an already-read parser batch
  synchronously. Pausing cannot interrupt that batch. The pause decision reserves
  its remaining bytes and a conservative frame count derived from `tail_size`
  before later socket reads are allowed. This absorbs ordinary bursts and startup
  delays; a batch exceeding the finite queue bounds can still overwrite data.
  An indefinitely stalled application can also trigger the peer's heartbeat
  timeout. Probe deadlines suspend while reading is deliberately paused, so
  unread PONGs do not cause a false local timeout.
- Readers await one readiness event directly; inserts and close wake it without
  creating per-message tasks or polling. A pending single-client reader can drain
  a payload queued just before close. Pool close clears its queue; pending readers
  from an old pool session cannot consume data after reentry.
- `WsConnection.get_dropped_messages()` counts exact overwrites by that
  listener; `WsSingle.get_dropped_messages()` and `WsPool.get_dropped_messages()`
  count exact overwrites throughout the wrapper's lifetime, including startup,
  failed handshakes, reconnects and retired pool sockets. Close does not reset
  these counters. Pool counts describe the shared buffer before deduplication;
  an overwritten redundant copy still counts, even if another copy arrived.
- Overwrite warnings through `mm_toolbox.websocket.connection` include the
  listener ID and count, sampled at the first loss and power-of-two thresholds
  thereafter. A multi-payload eviction can cross a threshold in one insert.
  Read the counters for exact totals; warning lines are not loss counts.
- Consumers that require continuity must check loss from the initial zero
  baseline before applying buffered startup messages and monitor disconnects
  even when no messages arrive. Hash deduplication and reconnection do not
  establish exchange sequence continuity. A fresh orderbook snapshot cannot
  repair already missing trades, candles or moving-average inputs.
- The standalone market-data examples stop on receive/SHM loss, rejected SHM
  writes, sequence gaps and disconnects. They disable automatic reconnect and
  propagate child failure to the parent, which exits nonzero. Restart the whole
  example to rebuild its state. Their bounded buffers keep overwrite-oldest
  semantics; they do not promise loss-free throughput.

## Benchmark results (2026-11-04)

These local-only runs used loopback WebSocket servers. Outbound send latency is
the synchronous `send_data()` call, not network round-trip time. Throughput runs
made 10,000 calls after 1,000 warmups; a separate 10,000-call sample measured
send latency. Connect p50s use 100 samples. The pool had three connections.
Latency samples follow the bulk throughput phase on the same connections.

| Outbound mode | Connect p50 (ms) | Throughput (msg/s) | Send p50 (ns/call) |
| --- | ---: | ---: | ---: |
| Single connection | 0.369 | 17,098 | 271,291 |
| Pool, fastest | 0.691 | 18,376 | 272,626 |
| Pool, broadcast | — | 22,349 | 652,021 |

Broadcast throughput counts three wire messages per `send_data()` call. The
server received all 21,000 single-connection frames and 84,000 pooled frames
across fastest and broadcast modes.

Inbound cases sent 512 unique 256-byte frames each. Paced delivery used a 1 ms
send interval; the post-idle case waited 20 ms before its burst. Each case had
zero missing, reordered, duplicate-app or unaccounted messages. The pool
received 1,536 wire frames per case and filtered 1,024 intentional duplicates.

| Receiver / case | Unique deliveries/s | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Single, paced | 809 | 0.106 | 0.222 | 0.347 |
| Single, startup burst | 189,548 | 0.064 | 0.110 | 0.126 |
| Single, post-idle burst | 177,930 | 0.092 | 0.129 | 0.151 |
| Pool, paced | 762 | 0.117 | 0.419 | 0.960 |
| Pool, startup burst | 76,237 | 0.060 | 0.103 | 0.124 |
| Pool, post-idle burst | 71,429 | 0.076 | 0.106 | 0.138 |

Inbound rate covers the interval from first source send to last unique app
delivery. Delay percentiles use all 512 same-host monotonic-clock observations
per case. The run used CPython 3.14.4, NumPy 2.5.4, Cython 3.3.0, Apple clang
21.0.0, macOS 26.6.2 arm64, Apple M2 (8 CPU cores, 16 GiB), at revision
`c5f9dba`. These measurements do not establish performance on other machines.

Reproduce from the repository root:

```sh
.venv/bin/python -u benchmarks/websocket/benchmark_local.py --mode both --operations 10000 --warmup 1000 --message-size 128 --pool-connections 3 --receive-messages 512 --receive-warmup 32 --receive-message-size 256 --receive-interval-ms 1.0 --receive-idle-ms 20 --receive-timeout 3
```
