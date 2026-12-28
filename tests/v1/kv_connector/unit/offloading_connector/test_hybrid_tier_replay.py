# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU: the real scheduler, KV cache manager, offloading connector and CPUOffloadingManager on a Qwen3.8-shaped
stack (full attention, two GDN groups, a DFlash sliding window). A conversation is served once, the GPU prefix cache is
dropped, and its next turn must come back from the tier. Transfers are not run: every job is reported done one step
later. This is the scheduling half of HyperQwen #405; the data half needs a card.
"""
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector import utils as U  # noqa: N812
from tests.v1.kv_connector.unit.utils import as_single_stage, create_model_runner_output, create_vllm_config, set_mtp_config
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

BLOCK, K, WINDOW, BUDGET = 448, 7, 2048, 2048


class TierSpec(U.MockOffloadingSpec):
    """The connector's scheduler side with the real CPU manager."""

    def get_manager(self):
        if not isinstance(self.manager, CPUOffloadingManager):
            self.manager = CPUOffloadingManager(num_chunks=20000)
        return self.manager


def stack(swa):
    att = dict(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = lambda: U.mamba_layer(block_size=BLOCK, enable_prefix_caching=True, num_speculative_blocks=K,
                                  shapes=((8, 8), (1, 8, 8)), dtypes=(torch.float32, torch.float32))
    groups = [U.make_kv_cache_group(["full"], AttentionSpec(**att)), U.make_kv_cache_group(["gdn0"], mamba()),
              U.make_kv_cache_group(["gdn1"], mamba())]
    if swa:
        groups.append(U.make_kv_cache_group(["draft"], DFlashSlidingWindowManager.layer_config(
            AttentionSpec(**att), sliding_window=WINDOW, num_speculative_tokens=K, max_in_flight_steps=2,
            num_lookahead_tokens=K + 1)))
    return groups


class Engine:
    def __init__(self, retention, swa=True, spec=True, tier=True, blocks=1500):
        cfg = create_vllm_config(block_size=BLOCK, max_num_batched_tokens=BUDGET, max_model_len=200000,
                                 disable_hybrid_kv_cache_manager=False, max_num_seqs=4)
        cfg.scheduler_config.async_scheduling = True
        cfg.model_config.max_model_len = 200000  # the stand-in model allows 2048
        cfg.cache_config.prefix_cache_retention_interval = retention
        if spec:
            set_mtp_config(cfg, 1)
        cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both",
            kv_connector_extra_config={"spec_name": "TierSpec", "spec_module_path": __name__}) if tier else None
        cfg.num_hash_lookahead_tokens = cfg._resolve_num_hash_lookahead_tokens()
        groups = stack(swa)
        kv = as_single_stage(KVCacheConfig(num_blocks=blocks, prefix_cache_retention_interval=retention, kv_cache_groups=groups, kv_cache_tensors=[
            KVCacheTensor(size=max(g.page_size_bytes for g in groups) * blocks, layers=list(g.layer_names),
                          layer_stride=U.uniform_spec(g).page_size_bytes * blocks,
                          block_stride=U.uniform_spec(g).page_size_bytes) for g in groups]))
        cfg.cache_config.num_gpu_blocks = blocks
        sbs, hbs = resolve_kv_cache_block_sizes(kv, cfg)
        self.s = AsyncScheduler(vllm_config=cfg, kv_cache_config=kv, collect_stats=True, block_size=sbs,
                                hash_block_size=hbs, structured_output_manager=StructuredOutputManager(cfg))
        init_none_hash(sha256)
        self.hasher = get_request_block_hasher(hbs, sha256, self.s.num_hash_lookahead_tokens)
        assert self.s.max_model_len == 200000
        self.n = 0

    def serve(self, prompt, reply=40):
        """Serve one request to its end; returns (cached on the GPU, loaded from the tier, computed in prefill)."""
        self.n += 1
        params = SamplingParams(max_tokens=reply, ignore_eos=True)
        params.update_from_generation_config({}, U.EOS_TOKEN_ID)
        req = Request(request_id=f"r{self.n}", prompt_token_ids=list(prompt), sampling_params=params,
                      pooling_params=None, block_hasher=self.hasher)
        self.s.add_request(req)
        pending, prefill, hit, loaded = [], 0, None, [0]
        if self.s.connector:
            real = type(self.s.connector).update_state_after_alloc

            def spy(request, blocks, n, *a, **k):
                loaded[0] += n
                return real(self.s.connector, request, blocks, n, *a, **k)
            self.s.connector.update_state_after_alloc = spy
        for step in range(4000):
            out = self.s.schedule()
            new = [r for r in out.scheduled_new_reqs if r.req_id == req.request_id]
            if new and hit is None:
                hit = new[0].num_computed_tokens
            if hit is not None and req.num_output_tokens == 0 and prefill < len(prompt) - hit:
                prefill += out.num_scheduled_tokens.get(req.request_id, 0)
            meta, done, recv = out.kv_connector_metadata, OffloadingWorkerMetadata(), set()
            if meta is not None:
                for j, job in {**meta.load_jobs, **meta.store_jobs}.items():
                    done.mark_completed(j)
                    if j in meta.load_jobs and not job.sync:
                        recv.add(job.req_id)
            ran = [r for r in self.s.running if r.request_id in out.num_scheduled_tokens]
            kw = dict(finished_sending=set(), finished_recving=recv, kv_connector_worker_meta=done) if self.s.connector else {}
            res = create_model_runner_output(ran, token_id=7, **kw)
            # a chunk inside the prompt samples nothing
            res.sampled_token_ids = [[7] if r.num_computed_tokens >= r.num_prompt_tokens else [] for r in ran]
            pending.append((out, res))
            if len(pending) > 1:
                self.s.update_from_output(*pending.pop(0))
            if req.is_finished() and not self.s.requests and not self.s.finished_req_ids and step > 5:
                break
        else:
            raise AssertionError(f"did not finish: status {req.status} computed {req.num_computed_tokens} out {req.num_output_tokens} placeholders {req.num_output_placeholders} spec {len(req.spec_token_ids)} reqs {list(self.s.requests)} fin {self.s.finished_req_ids} last {out.num_scheduled_tokens}")
        while pending:
            self.s.update_from_output(*pending.pop(0))
        assert req.num_output_tokens == reply, req.num_output_tokens
        return dict(hit=hit, external=loaded[0], tokens=list(req.all_token_ids))


@pytest.mark.parametrize("swa", [True, False], ids=["dflash", "noswa"])
@pytest.mark.parametrize("spec", [True, False], ids=["spec", "nospec"])
@pytest.mark.parametrize("retention", [0, None])
@pytest.mark.parametrize("length", [8000, 20000, 32768, 40100, 59000])
def test_next_turn_comes_back_from_the_tier(length, retention, spec, swa):
    e = Engine(retention, swa=swa, spec=spec)
    first = e.serve([11 + i % 97 for i in range(length)])
    assert first["hit"] == 0
    assert e.s.reset_prefix_cache()
    second = e.serve(first["tokens"] + [5] * 1046)
    # at most one step's budget and one block are computed again
    assert second["external"] >= length - BUDGET - BLOCK


def test_without_a_tier_nothing_comes_back():
    e = Engine(0, tier=False)
    first = e.serve([11 + i % 97 for i in range(32768)])
    assert e.s.reset_prefix_cache()
    assert e.serve(first["tokens"] + [5] * 1046)["hit"] == 0


def test_the_gpu_alone_serves_the_next_turn():
    e = Engine(0)
    first = e.serve([11 + i % 97 for i in range(32768)])
    second = e.serve(first["tokens"] + [5] * 1046)
    assert second["hit"] >= 32768 - BUDGET - BLOCK and second["external"] == 0


@pytest.mark.parametrize("retention", [0, None])
def test_the_setting_arrives(retention):
    e = Engine(retention)
    got = {type(m).__name__: m.retention_interval for m in e.s.kv_cache_manager.coordinator.single_type_managers}
    assert set(got.values()) == {retention}
