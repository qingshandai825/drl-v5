from __future__ import annotations

import argparse

from src.config import load_config
from src.experiments import global_ppo_dynamic_network_analyze as analysis


_original_paired_sensitivity = analysis.paired_sensitivity


def _paired_with_trace_support(config, models, states):
    center_base = {
        str(center["center_id"]): float(center["base_network_delay_s"])
        for center in config["topology"]["centers"]
    }
    supported_states = []
    for state in states:
        copied = dict(state)
        copied["raw_nodes"] = []
        for raw in state["raw_nodes"]:
            node = dict(raw)
            # The paired probe uses the two values actually present in Combined:
            # base and base+20 ms. Other observation features remain untouched.
            node["network_delay"] = center_base[str(node["center_id"])]
            copied["raw_nodes"].append(node)
        supported_states.append(copied)
    return _original_paired_sensitivity(config, models, supported_states)


def run(config, output_dir):
    analysis.paired_sensitivity = _paired_with_trace_support
    return analysis.run(config, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_dynamic_network_diagnosis")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir))


if __name__ == "__main__":
    main()
