"""Per-episode prompt-and-result cache modeled after SGLang's RadixAttention (D39).

A radix tree over prompt strings (system + NUL + user). A node that ends a cached prompt holds the raw model output,
the run that produced it and its token counts. match() returns how many leading characters some cached prompt shares
with the new one (what a prefix KV cache could reuse) and the output if the whole prompt is cached. Eviction removes the
entries of the given runs (the fault identity given to recovery replaces SGLang's LRU, D41) and prunes empty leaves.
"""
from __future__ import annotations

import time


class _Node:
    __slots__ = ("edges", "entry")

    def __init__(self):
        self.edges: dict = {}      # first char -> (label, child)
        self.entry = None          # (text, run_id, prompt_tokens, completion_tokens) if a prompt ends here


def _common(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class RadixCache:
    def __init__(self):
        self.root = _Node()
        self.time_s = 0.0          # lookup / insert / evict overhead

    def match(self, key: str):
        """(shared prefix length, entry or None). entry is set only when the whole key is cached."""
        t0 = time.perf_counter()
        node, i = self.root, 0
        while i < len(key):
            edge = node.edges.get(key[i])
            if edge is None:
                break
            label, child = edge
            k = _common(label, key[i:])
            i += k
            if k < len(label):             # ends inside an edge: shares i characters, no entry
                node = None
                break
            node = child
        entry = node.entry if node is not None and i == len(key) else None
        self.time_s += time.perf_counter() - t0
        return i, entry

    def insert(self, key: str, text: str, run_id: str, prompt_tokens: int = 0, completion_tokens: int = 0):
        t0 = time.perf_counter()
        node, i = self.root, 0
        while i < len(key):
            edge = node.edges.get(key[i])
            if edge is None:
                child = _Node()
                node.edges[key[i]] = (key[i:], child)
                node, i = child, len(key)
                break
            label, child = edge
            k = _common(label, key[i:])
            if k < len(label):                     # split the edge
                mid = _Node()
                mid.edges[label[k]] = (label[k:], child)
                node.edges[key[i]] = (label[:k], mid)
                child = mid
            node, i = child, i + k
        node.entry = (text, run_id, prompt_tokens, completion_tokens)
        self.time_s += time.perf_counter() - t0

    def evict(self, run_ids):
        """Drop the entries produced by run_ids and prune leaves left empty."""
        t0 = time.perf_counter()
        drop = set(run_ids)

        def walk(node) -> bool:            # True if node is now empty and can be removed
            if node.entry is not None and node.entry[1] in drop:
                node.entry = None
            for c, (label, child) in list(node.edges.items()):
                if walk(child):
                    del node.edges[c]
            return node.entry is None and not node.edges

        walk(self.root)
        self.time_s += time.perf_counter() - t0
