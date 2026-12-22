import pytest
from tiny_inference.config import load_config, validate_config
from tiny_inference.model import TinyTransformer
from tiny_inference.scheduler import BatchScheduler, Request


def _model():
    return TinyTransformer(vocab_size=300, d_model=16, hidden=32, seed=5)


def test_scheduler_respects_batch_limit_and_latency():
    sched = BatchScheduler(_model(), max_batch=2)
    for i in range(5):
        sched.submit(Request(f"r{i}", [10 + i, 20], max_new_tokens=4))
    results, summary = sched.run()
    assert len(results) == 5
    assert all(len(r.generated_ids) == 4 for r in results)
    # 5 requests, 2 slots, 4 ticks each: waves finish at ticks 4, 8, 12
    assert sorted(r.finished_tick for r in results) == [4, 4, 8, 8, 12]
    assert summary["total_generated_tokens"] == 20
    assert summary["mean_wait_ticks"] > 0
    assert summary["tokens_per_second"] > 0


def test_scheduler_arrival_ticks():
    sched = BatchScheduler(_model(), max_batch=4)
    sched.submit(Request("early", [1, 2], max_new_tokens=2, arrival_tick=0))
    sched.submit(Request("late", [3, 4], max_new_tokens=2, arrival_tick=10))
    results, _summary = sched.run()
    by_id = {r.request_id: r for r in results}
    assert by_id["early"].finished_tick == 2
    assert by_id["late"].admitted_tick == 10
    assert by_id["late"].finished_tick == 12


def test_scheduler_rejects_bad_requests():
    sched = BatchScheduler(_model())
    with pytest.raises(ValueError):
        sched.submit(Request("x", [], max_new_tokens=1))
    with pytest.raises(ValueError):
        BatchScheduler(_model(), max_batch=0)


def test_config_validation():
    assert validate_config({})["d_model"] == 24
    with pytest.raises(ValueError):
        validate_config({"unknown": 1})
    with pytest.raises(ValueError):
        validate_config({"sampling": "beam"})
    with pytest.raises(ValueError):
        validate_config({"vocab_size": 300, "num_merges": 160})  # 256+160 > 300
    with pytest.raises(ValueError):
        validate_config({"temperature": 0})
    assert load_config(None)["max_batch"] == 4
