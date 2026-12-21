import fedoo as fd
import numpy as np
import pytest


def make_mesh():
    fd.ModelingSpace("2Dplane")
    return fd.Mesh(
        np.array([[0, 0], [1, 0], [0, 1], [1, 0], [1, 0], [1, 1]], dtype=float),
        np.array([[0, 1, 2], [4, 5, 2]]),
        "tri3",
        node_sets={"edge": np.array([3, 5])},
    )


@pytest.mark.parametrize(
    "pairs", [[[1, 3], [3, 4]], [[3, 4], [1, 3]], [[1, 4], [1, 3]]]
)
def test_compaction_preserves_input_order_connectivity_and_node_sets(pairs):
    mesh = make_mesh()
    couples = np.array(pairs)
    expected_nodes = mesh.nodes[[0, 1, 2, 5]].copy()
    mesh.merge_nodes(couples)
    np.testing.assert_array_equal(couples, pairs)
    np.testing.assert_array_equal(mesh.nodes, expected_nodes)
    np.testing.assert_array_equal(mesh.elements, [[0, 1, 2], [1, 3, 2]])
    np.testing.assert_array_equal(mesh.node_sets["edge"], [1, 3])


def test_merge_cycle_leaves_mesh_intact():
    mesh = make_mesh()
    with pytest.raises(ValueError, match="Circular"):
        mesh.merge_nodes(np.array([[3, 4], [4, 3]]))
    assert mesh.n_nodes == 6
