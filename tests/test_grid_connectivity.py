"""Check local node order, triangle order and global IDs on a non-square grid."""

import fedoo as fd
import numpy as np
import pytest
from fedoo.mesh.structured_mesh import structured_mesh_2D


@pytest.mark.parametrize(
    "elm_type, first_row",
    [
        ("quad4", [[0, 1, 6, 5], [1, 2, 7, 6], [2, 3, 8, 7], [3, 4, 9, 8]]),
        (
            "tri3",
            [
                [0, 1, 5],
                [1, 2, 6],
                [2, 3, 7],
                [3, 4, 8],
                [1, 6, 5],
                [2, 7, 6],
                [3, 8, 7],
                [4, 9, 8],
            ],
        ),
        ("quad9", [[0, 2, 12, 10, 1, 7, 11, 5, 6], [2, 4, 14, 12, 3, 9, 13, 7, 8]]),
        (
            "tri6",
            [
                [0, 2, 10, 1, 6, 5],
                [2, 4, 12, 3, 8, 7],
                [2, 12, 10, 7, 11, 6],
                [4, 14, 12, 9, 13, 8],
            ],
        ),
    ],
)
def test_rectangle_and_appended_patch(elm_type, first_row):
    fd.ModelingSpace("2Dplane")
    expected = np.array(first_row)
    if elm_type in ("tri3", "quad4"):
        expected = np.vstack((expected, expected + 5))
    rectangle = fd.mesh.rectangle_mesh(5, 3, elm_type=elm_type)
    np.testing.assert_array_equal(rectangle.elements, expected)

    # Number boundary nodes counterclockwise, then insert the three interior nodes.
    ids = np.array([0, 1, 2, 3, 4, 11, 12, 13, 14, 5, 10, 9, 8, 7, 6])
    nodes = rectangle.nodes[np.argsort(ids)[:12]]
    previous = np.arange(expected.shape[1]).reshape(1, -1)
    mesh = fd.Mesh(nodes, previous.copy(), elm_type)
    result = structured_mesh_2D(
        mesh, [0, 1, 2, 3, 4], [4, 5, 6], [6, 7, 8, 9, 10], [10, 11, 0], method=3
    )
    np.testing.assert_array_equal(result.elements, np.vstack((previous, ids[expected])))
    np.testing.assert_array_equal(result.nodes[ids], rectangle.nodes)
    np.testing.assert_array_equal(mesh.elements, previous)


def test_quad8_midside_node_blocks():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 2, elm_type="quad8")
    np.testing.assert_array_equal(
        mesh.elements, [[0, 1, 4, 3, 6, 11, 8, 10], [1, 2, 5, 4, 7, 12, 9, 11]]
    )
    np.testing.assert_array_equal(mesh.node_sets["right"], [2, 5, 12])
