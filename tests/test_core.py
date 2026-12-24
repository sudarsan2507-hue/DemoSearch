"""Unit tests for the core search code: graph, generator, verifier, search, stats and Sudoku."""
import math

import pytest

from fags import Edge, FailureType, KnowledgeGraph, Node, SearchResult
from fags.baseline_search import baseline_search
from fags.codegen import extract_code
from fags.graph_generator import generate_dataset
from fags.stats import cluster_bootstrap_ci, holm
from fags.sudoku_env import SudokuTree, parse
from fags.verifier import Verifier


# ---------- knowledge graph ----------

def test_graph_skips_duplicate_edges():
    g = KnowledgeGraph()
    g.add_node(Node("a", "A", "entity"))
    g.add_node(Node("b", "B", "entity"))
    g.add_edge(Edge("a", "b", "capital_of"))
    g.add_edge(Edge("a", "b", "capital_of"))   # same edge again
    g.add_edge(Edge("a", "b", "located_in"))   # new relation
    assert g.node_count() == 2
    assert g.edge_count() == 2
    assert [e.relation for e in g.get_neighbors("a")] == ["capital_of", "located_in"]
    assert g.get_neighbors("missing") == []
    assert g.get_node("missing") is None


# ---------- graph generator ----------

@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(num_nodes=200, num_queries=40, seed=7)


def test_generator_is_deterministic():
    g1, q1 = generate_dataset(num_nodes=150, num_queries=10, seed=3)
    g2, q2 = generate_dataset(num_nodes=150, num_queries=10, seed=3)
    assert g1.node_count() == g2.node_count()
    assert g1.edge_count() == g2.edge_count()
    assert [q.gold_path for q in q1] == [q.gold_path for q in q2]


def test_gold_paths_exist_in_graph(dataset):
    graph, queries = dataset
    assert queries
    for q in queries:
        assert q.gold_path[0] == q.start_node
        assert q.gold_path[-1] == q.answer_node
        assert len(q.gold_relations) == len(q.gold_path) - 1
        # every hop of the gold path is a real edge with the gold relation
        for src, dst, rel in zip(q.gold_path, q.gold_path[1:], q.gold_relations):
            assert any(e.target == dst and e.relation == rel for e in graph.get_neighbors(src)), (q.id, src, dst, rel)


def test_fixed_generator_has_no_self_contradicting_gold_paths(dataset):
    # The old generator bug made 3+ hop gold paths contradict themselves.
    graph, queries = dataset
    for q in queries:
        seen = {}
        for node_id in q.gold_path:
            for k, v in graph.get_node(node_id).evidence.items():
                assert seen.setdefault(k, v) == v, (q.id, k)


# ---------- verifier ----------

def test_verifier_scores_are_in_range_and_repeatable(dataset):
    graph, queries = dataset
    q = queries[0]
    edges = graph.get_neighbors(q.start_node)
    s1 = [Verifier(seed=1).score(q, e) for e in edges]
    s2 = [Verifier(seed=1).score(q, e) for e in edges]
    assert s1 == s2
    assert all(0.0 <= s <= 1.0 for s in s1)


def test_noise_free_verifier_prefers_gold_relation(dataset):
    graph, queries = dataset
    v = Verifier(noise_std=0.0)
    wins = 0
    for q in queries:
        edges = graph.get_neighbors(q.start_node)
        best = max(edges, key=lambda e: v.score(q, e))
        wins += best.relation == q.gold_relations[0]
    # keywords come from the gold relations, so the clean verifier should usually pick them
    assert wins / len(queries) > 0.5


# ---------- greedy baseline ----------

def test_baseline_search_returns_a_consistent_result(dataset):
    graph, queries = dataset
    for q in queries[:10]:
        r = baseline_search(graph, q, Verifier(seed=0), max_depth=8)
        assert isinstance(r, SearchResult)
        assert r.path[0] == q.start_node
        assert len(r.path) <= 9
        assert r.success == (r.path[-1] == q.answer_node)
        assert r.success == (r.failure_type is FailureType.NONE)
        # the path only follows real edges
        for src, dst in zip(r.path, r.path[1:]):
            assert any(e.target == dst for e in graph.get_neighbors(src))


# ---------- statistics ----------

def test_holm_known_values():
    adj = holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_holm_caps_at_one_and_keeps_order():
    adj = holm([0.5, 0.9, 0.2])
    assert max(adj) <= 1.0
    assert adj[2] <= adj[0] <= adj[1]


def test_cluster_bootstrap_ci_brackets_the_mean():
    x = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    clusters = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    mean, lo, hi = cluster_bootstrap_ci(x, clusters, n_boot=500, seed=1)
    assert mean == pytest.approx(0.7)
    assert lo <= mean <= hi
    assert 0.0 <= lo and hi <= 1.0


# ---------- Sudoku environment ----------

PUZZLE = "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
SOLUTION = "534678912672195348198342567859761423426853791713924856961537284287419635345286179"


def _solve(tree, path=()):
    if tree.is_goal(path):
        return path
    for child, _ in tree.children(path):
        found = _solve(tree, child)
        if found is not None:
            return found
    return None


def test_parse_reads_blanks_as_zero():
    grid = parse("1.3" + "0" * 78)
    assert grid[:3] == [1, 0, 3]
    assert len(grid) == 81


def test_sudoku_tree_search_finds_the_known_solution():
    tree = SudokuTree(PUZZLE)
    goal = _solve(tree)
    assert goal is not None
    node = tree.node(goal)
    digits = [int(math.log2(d)) + 1 for d in node.dom]
    assert "".join(map(str, digits)) == SOLUTION


# ---------- code-repair helper ----------

def test_extract_code_takes_the_longest_block_and_drops_thinking():
    text = "<think>```python\nbad()\n```</think>\nHere:\n```python\ndef f(x):\n    return x + 1\n```\n```py\nf(1)\n```"
    assert extract_code(text) == "def f(x):\n    return x + 1"
    assert extract_code("plain answer") == "plain answer"
