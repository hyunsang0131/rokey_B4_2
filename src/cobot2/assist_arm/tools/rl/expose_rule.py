"""Comparison policy that prefers uncovering the next required dish."""

from collections import Counter


def expose_rule(obs, candidates):
    if obs['mode'] != 'set_table':
        return 0
    needed = Counter(item for _, item in obs['remaining'])
    for index, action in enumerate(candidates):
        if action.dst_site != 'table' or action.source_depth != 0:
            continue
        stack = obs['storage'][action.src]
        if len(stack) >= 2:
            uncovered = stack[-2]
            if needed[uncovered] > int(uncovered == action.item):
                return index
    return 0


expose_rule.rule_ordered_candidates = True
