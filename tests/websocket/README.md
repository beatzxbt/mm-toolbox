# WebSocket Testing Suite

This directory contains comprehensive tests for the mm-toolbox WebSocket implementation.

## Test Structure

### Connection tests (`connection/`)

- Configuration and state: `test_config.py`, `test_state_machine.py`
- Callbacks, sends, fragmentation, and reconnects: `test_callbacks.py`, `test_send_operations.py`, `test_reconnection.py`
- Heartbeat ordering, receive lifecycle, and loss tracking: `test_heartbeat_ordering.py`, `test_receive_lifecycle.py`, `test_receive_loss.py`
- Compiled Cython behavior: `test_native.py` and its `test_native.pyx` support module

### Single-client tests (`single/`)

- Configuration and lifecycle: `test_config.py`, `test_context_manager.py`
- Message callbacks and iteration: `test_message_callback.py`, `test_async_iteration.py`
- Connection failure and recovery: `test_error_scenarios.py`

### Pool tests (`pool/`)

- Configuration and lifecycle: `test_config.py`, `test_context_manager.py`
- Connection management, sends, and eviction: `test_connection_mgmt.py`, `test_send_operations.py`, `test_eviction.py`
- Errors, iteration, and hash history: `test_error_scenarios.py`, `test_async_iteration.py`, `test_hash_history.py`

### Integration tests (`integration/`)

- End-to-end and realistic workflows: `test_end_to_end.py`, `test_realistic_workflows.py`
- Receive bursts and verified TLS backpressure: `test_receive_bursts.py`, `test_tls_backpressure.py`

### Live Binance tests (`integration/test_live_binance.py`)

- **Smoke coverage**: BTC futures `@bookTicker` for both `WsSingle` and `WsPool`
- **Strict decoding**: Typed `msgspec` decoders with strict parsing (no permissive fallback)
- **Deterministic validation**: Schema and event freshness checks
- **Pool coverage**: Active connection checks plus strict message validation
- **Benchmark handoff**: Live load/latency benchmarks live in `benchmarks/websocket/benchmark_live_binance.py`

**Note**: Live tests require `--run-live` and internet connectivity; all other tests run fully offline against local servers with zero permanent skips.

## Running Tests

### Prerequisites
```bash
# Build the Cython library and native test extensions first
make build
```

### Basic Test Execution
```bash
# Run all websocket tests (enforcing native Cython test modules)
PYTHONPATH=src uv run pytest --require-native -W always -o asyncio_debug=true tests/websocket/ -v

# Run specific test categories
PYTHONPATH=src uv run pytest --require-native tests/websocket/connection/ -v
PYTHONPATH=src uv run pytest --require-native tests/websocket/single/ -v
PYTHONPATH=src uv run pytest --require-native tests/websocket/pool/ -v
PYTHONPATH=src uv run pytest --require-native tests/websocket/integration/ -v
```

### Live Tests (Require Internet)
```bash
# Run futures smoke tests
PYTHONPATH=src uv run pytest tests/websocket/integration/test_live_binance.py --run-live -v -s

# Run all tests including live tests
PYTHONPATH=src uv run pytest --require-native tests/websocket/ --run-live -v
```

### Test Options
- `--require-native`: Fail instead of skipping if Cython test extensions are missing
- `--run-live`: Enable live tests that require internet connection
- `--live-timeout 60`: Set timeout for live tests (default: 30s)
- `-W always -o asyncio_debug=true`: Surface all warnings and asyncio lifecycle issues

## Troubleshooting

1. **Import Errors**: Ensure Cython extensions are built with `make build`.
2. **Live Test Failures**: Check internet connection and Binance API status:
   ```bash
   PYTHONPATH=src uv run pytest tests/websocket/integration/test_live_binance.py::TestLiveBinanceFutures::test_single_btc_bookticker_smoke --run-live -v -s
   ```
3. **Timeout Issues**: Increase timeout for slow live connections with `--live-timeout 60`.
