import pandas as pd

from src.experiments.stratified_attribution_sample_expansion import _material, _tradeoff


def _node(delay=0.02, service=0.04, backlog=0.02, queue=0, batch=1):
    return {
        "network_delay": delay,
        "adjusted_t1": service,
        "committed_backlog": backlog,
        "waiting_queue_length": queue,
        "post_dispatch_same_type_count": batch,
    }


def test_pairwise_network_and_compute_tradeoffs_use_opposing_features():
    nodes = [_node() for _ in range(9)]
    # N1 has better network but worse backlog; N2 has better compute but worse network.
    nodes[0] = _node(delay=0.005, service=0.05, backlog=0.20)
    nodes[1] = _node(delay=0.030, service=0.020, backlog=0.01)
    thresholds = {"network": .015, "service": .017, "backlog": .04,
                  "queue": 2.0, "batch": 2.0}
    network, network_severity = _tradeoff(nodes, "network_delay", .015, thresholds)
    compute, compute_severity = _tradeoff(nodes, "adjusted_t1", .017, thresholds)
    assert network and network_severity > 0
    assert compute and compute_severity > 0


def test_material_requires_large_positive_gain_and_positive_ci():
    assert _material(pd.Series({
        "DELTA_PAIRWISE_LOCAL_OVER_OWN": .06,
        "DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW": .01,
        "DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH": .10,
    })) is True
    assert _material(pd.Series({
        "DELTA_PAIRWISE_LOCAL_OVER_OWN": -.01,
        "DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW": -.03,
        "DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH": .01,
    })) is False
    assert _material(pd.Series({
        "DELTA_PAIRWISE_LOCAL_OVER_OWN": .04,
        "DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW": -.01,
        "DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH": .08,
    })) == "Inconclusive"
