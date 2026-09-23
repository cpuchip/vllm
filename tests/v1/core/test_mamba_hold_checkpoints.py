# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MAMBA_ALIGN_KEEP_CHECKPOINTS: cached Mamba states held until the request ends."""

import pytest

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

BLOCK = 16


@pytest.fixture(autouse=True)
def _hash_seed():
    init_none_hash(sha256)


def _manager(monkeypatch, hold, retention_interval, num_blocks=80):
    monkeypatch.setenv("VLLM_MAMBA_ALIGN_KEEP_CHECKPOINTS", "1" if hold else "0")
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(BLOCK, num_blocks, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=BLOCK,
        retention_interval=retention_interval,
    )
    mamba = [
        m
        for m in manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    ]
    assert len(mamba) == 1
    assert mamba[0]._hold_checkpoints is hold
    return manager, mamba[0]


def _prefill(manager, request, chunk_ends):
    blocks, hit, junction = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = junction
    computed, prefix_hit = hit, (hit, blocks)
    for end in chunk_ends:
        manager.new_step_starts()
        assert manager.allocate_slots(request, end - computed, *prefix_hit)
        prefix_hit = ()
        request.num_computed_tokens = computed = end
    return hit


def _decode(manager, request, until):
    while request.num_computed_tokens < until:
        request.append_output_token_ids(7)
        manager.new_step_starts()
        assert manager.allocate_slots(request, 1)
        request.num_computed_tokens += 1


def _assert_all_free(manager, free_at_start):
    pool = manager.block_pool
    assert pool.get_num_free_blocks() == free_at_start
    assert all(b.ref_cnt == 0 for b in pool.blocks if not b.is_null)


@pytest.mark.parametrize("retention_interval", [None, 0])
@pytest.mark.parametrize("hold", [False, True])
def test_hold_is_bounded_and_released(monkeypatch, hold, retention_interval):
    manager, mamba = _manager(monkeypatch, hold, retention_interval)
    free_at_start = manager.block_pool.get_num_free_blocks()
    request = make_request("r", list(range(10 * BLOCK + 5)), BLOCK, sha256)
    ends = [2 * BLOCK, 4 * BLOCK, 6 * BLOCK, 8 * BLOCK, 10 * BLOCK, 10 * BLOCK + 5]
    _prefill(manager, request, ends)

    held = mamba._held_checkpoints.get("r", [])
    if hold:
        assert 1 <= len(held) <= 3
        assert all(b.ref_cnt >= 1 and b.block_hash is not None for b in held)
        assert len({b.block_id for b in held}) == len(held)
    else:
        assert not held

    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    assert not mamba._held_checkpoints
    _assert_all_free(manager, free_at_start)


def test_held_states_are_evicted_last(monkeypatch):
    manager, mamba = _manager(monkeypatch, True, None)
    request = make_request("r", list(range(6 * BLOCK + 5)), BLOCK, sha256)
    _prefill(manager, request, [2 * BLOCK, 4 * BLOCK, 6 * BLOCK, 6 * BLOCK + 5])
    # One cached state past the prompt, which is not held.
    _decode(manager, request, 7 * BLOCK)
    held = {b.block_id for b in mamba._held_checkpoints["r"]}
    live = {b.block_id for b in mamba.req_to_blocks["r"] if b.block_hash is not None}
    assert held and live - held

    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    order = manager.block_pool.free_block_queue.get_all_free_blocks()
    assert {b.block_id for b in order[-len(held) :]} == held


@pytest.mark.parametrize(
    "status",
    [
        RequestStatus.FINISHED_ABORTED,
        RequestStatus.FINISHED_LENGTH_CAPPED,
        RequestStatus.PREEMPTED,
    ],
)
@pytest.mark.parametrize("stop_after", [1, 3, 5])
def test_no_block_is_left_behind(monkeypatch, status, stop_after):
    manager, mamba = _manager(monkeypatch, True, 0)
    free_at_start = manager.block_pool.get_num_free_blocks()
    prompt = list(range(10 * BLOCK + 5))
    ends = [2 * BLOCK, 4 * BLOCK, 6 * BLOCK, 8 * BLOCK, 10 * BLOCK]
    for round_ in range(3):
        # Rounds two and three resume from the states the round before left.
        request = make_request(f"r{round_}", prompt, BLOCK, sha256)
        blocks, hit, _ = manager.get_computed_blocks(request)
        del blocks
        _prefill(manager, request, [e for e in ends[:stop_after] if e > hit])
        request.status = status
        manager.free(request)
        assert not mamba._held_checkpoints
        _assert_all_free(manager, free_at_start)


def test_held_state_survives_other_traffic(monkeypatch):
    """The reason for the option: this request decodes past its prompt while
    other requests' blocks run through the pool. Its follow-up turn resumes
    only if the prompt's state was held."""
    hits = {}
    for hold in (False, True):
        manager, _ = _manager(monkeypatch, hold, None, num_blocks=48)
        prompt = [1] * (6 * BLOCK + 5)
        turn1 = make_request("t1", prompt, BLOCK, sha256)
        _prefill(manager, turn1, [2 * BLOCK, 4 * BLOCK, 6 * BLOCK, 6 * BLOCK + 5])
        _decode(manager, turn1, 8 * BLOCK + 2)
        for i in range(8):
            other = make_request(f"o{i}", [100 + i] * (5 * BLOCK), BLOCK, sha256)
            _prefill(manager, other, [2 * BLOCK, 4 * BLOCK, 5 * BLOCK])
            other.status = RequestStatus.FINISHED_STOPPED
            manager.free(other)
        turn1.status = RequestStatus.FINISHED_STOPPED
        manager.free(turn1)
        turn2 = make_request("t2", prompt + [2] * 20, BLOCK, sha256)
        hits[hold] = manager.get_computed_blocks(turn2)[1]
    assert hits == {False: 0, True: 6 * BLOCK}
