"""Static and runtime protocol assignability tests for all ringbuffers.

Verified both by pytest at runtime and statically by `ty check`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mm_toolbox.ringbuffer import (
    AsyncRingBufferConsumerProtocol,
    AsyncRingBufferProtocol,
    BytesRingBuffer,
    BytesRingBufferFast,
    GenericRingBuffer,
    RingBufferConsumerProtocol,
    RingBufferProducerProtocol,
    RingBufferProtocol,
    SupportsAsyncConsume,
)
from mm_toolbox.ringbuffer.shm import (
    ShmMpscConsumer,
    ShmMpscProducer,
    ShmSpscConsumer,
    ShmSpscProducer,
)


def _accept_ringbuffer(rb: RingBufferProtocol[bytes]) -> int:
    return len(rb)


def _accept_async_ringbuffer(rb: AsyncRingBufferProtocol[bytes]) -> int:
    return len(rb)


def _accept_generic_ringbuffer(rb: RingBufferProtocol[int]) -> int:
    return len(rb)


def _accept_generic_async_ringbuffer(rb: AsyncRingBufferProtocol[int]) -> int:
    return len(rb)


def _accept_producer(prod: RingBufferProducerProtocol[bytes]) -> int:
    return len(prod)


def _accept_consumer(cons: RingBufferConsumerProtocol[bytes]) -> bytes | None:
    return cons.peekleft()


def _accept_async_consumer(
    cons: AsyncRingBufferConsumerProtocol[bytes],
) -> bytes | None:
    return cons.peekright()


def _accept_supports_async(cons: SupportsAsyncConsume[bytes]) -> object:
    return cons.aconsume_iterable


def test_in_process_protocol_assignability() -> None:
    """In-process ringbuffers statically and dynamically satisfy all relevant protocols."""
    gb: GenericRingBuffer[int] = GenericRingBuffer(4)
    bb = BytesRingBuffer(4)
    fb = BytesRingBufferFast(4)

    assert _accept_generic_ringbuffer(gb) == 0
    assert _accept_generic_async_ringbuffer(gb) == 0

    for buf in (bb, fb):
        assert _accept_ringbuffer(buf) == 0
        assert _accept_async_ringbuffer(buf) == 0
        assert _accept_producer(buf) == 0
        assert _accept_supports_async(buf) is not None

    bb.insert(b"hello")
    fb.insert(b"world")
    assert _accept_consumer(bb) == b"hello"
    assert _accept_async_consumer(bb) == b"hello"
    assert _accept_consumer(fb) == b"world"
    assert _accept_async_consumer(fb) == b"world"


@pytest.mark.skipif(os.name != "posix", reason="POSIX shared memory")
def test_shm_protocol_assignability(tmp_path: Path) -> None:
    """SPSC and MPSC SHM producers and consumers statically satisfy split protocols."""
    spsc_path = str(tmp_path / "proto_spsc.bin")
    mpsc_path = str(tmp_path / "proto_mpsc.bin")

    with ShmSpscProducer(spsc_path, 256, unlink_on_close=True) as spsc_prod:
        with ShmSpscConsumer(spsc_path) as spsc_cons:
            assert _accept_producer(spsc_prod) == 0
            assert _accept_consumer(spsc_cons) is None
            assert _accept_async_consumer(spsc_cons) is None
            assert _accept_supports_async(spsc_cons) is not None
            assert spsc_prod.insert(b"spsc")
            assert _accept_consumer(spsc_cons) == b"spsc"
            assert _accept_async_consumer(spsc_cons) == b"spsc"

    with ShmMpscProducer(
        mpsc_path, 512, num_rings=2, unlink_on_close=True
    ) as mpsc_prod:
        with ShmMpscConsumer(mpsc_path) as mpsc_cons:
            assert _accept_producer(mpsc_prod) == 0
            assert _accept_consumer(mpsc_cons) is None
            assert _accept_async_consumer(mpsc_cons) is None
            assert _accept_supports_async(mpsc_cons) is not None
            assert mpsc_prod.insert(b"mpsc")
            assert _accept_consumer(mpsc_cons) == b"mpsc"
            assert _accept_async_consumer(mpsc_cons) == b"mpsc"
