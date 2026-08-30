from src.core.task import Task
from src.experiments.reorder_opportunity_audit import (
    classify_local_queue, queue_length_bin, type_count_bin,
)


def tasks(sequence):
    return [Task(str(index), kind, 0.0, 1.0)
            for index, kind in enumerate(sequence)]


def test_fifo_batch_is_not_counted_as_cross_barrier():
    result = classify_local_queue(tasks(["resnet"] * 4 + ["bert"]))
    assert result["state_class"] == "FIFO_BATCH_AVAILABLE"
    assert result["fifo_batch_available"]
    assert not result["cross_barrier_batch_available"]


def test_true_cross_barrier_opportunity_requires_four_waiting_of_type():
    result = classify_local_queue(tasks(
        ["resnet", "bert", "resnet", "resnet", "resnet"]))
    assert result["state_class"] == "CROSS_BARRIER_BATCH_AVAILABLE"
    assert result["waiting_resnet_count"] == 4
    assert result["type_count_sufficient"]


def test_short_mixed_queue_has_no_batch_available():
    result = classify_local_queue(tasks(["resnet", "bert", "resnet"]))
    assert result["state_class"] == "NO_BATCH_AVAILABLE"
    assert result["no_batch_available"]


def test_both_reorder_types_are_identified_only_behind_mixed_prefix():
    result = classify_local_queue(tasks(
        ["resnet", "bert", "resnet", "bert",
         "resnet", "bert", "resnet", "bert"]))
    assert result["both_reorder_types_available"]
    assert result["cross_barrier_batch_available"]


def test_distribution_buckets_match_specification():
    assert [queue_length_bin(x) for x in (1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32)] == [
        "1", "2", "3", "4", "5-7", "5-7", "8-15", "8-15",
        "16-31", "16-31", ">=32"]
    assert [type_count_bin(x) for x in (0, 1, 2, 3, 4, 5, 7, 8)] == [
        "0", "1", "2", "3", "4", "5-7", "5-7", "8+"]
