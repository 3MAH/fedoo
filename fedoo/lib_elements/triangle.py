import numpy as np

from fedoo.lib_elements.element_base import Element2D


class ElementTriangle(Element2D):
    def __init__(self, n_elm_gp):
        if n_elm_gp == 0:  # if n_elm_gp == 0, we take the position of the nodes
            self.xi_pg = self.xi_nd
        else:
            self.xi_pg = self.get_gp_elm_coordinates(n_elm_gp)  # = np.c_[xi,eta]
            self.w_pg = self.get_gp_weight(n_elm_gp)

        self.shape_function_gp = self.shape_function(self.xi_pg)
        self.shape_function_derivative_gp = self.shape_function_derivative(self.xi_pg)

    def get_gp_elm_coordinates(self, n_elm_gp):
        if n_elm_gp == 1:
            return np.array([[1 / 3, 1 / 3]])
        elif n_elm_gp == 3:  # ordre exacte 2
            return np.array(
                [[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]
            )  # = np.c_[xi, eta]
        elif n_elm_gp == 4:  # ordre exacte 3
            return np.array(
                [[1 / 3, 1 / 3], [1 / 5, 1 / 5], [3 / 5, 1 / 5], [1 / 5, 3 / 5]]
            )
        elif n_elm_gp == 6:  # exact through degree 4
            a = 0.445948490915965
            b = 0.091576213509771
            return np.array(
                [
                    [a, a],
                    [1 - 2 * a, a],
                    [a, 1 - 2 * a],
                    [b, b],
                    [1 - 2 * b, b],
                    [b, 1 - 2 * b],
                ]
            )
        elif n_elm_gp == 7:  # exact through degree 5
            a = (6.0 + np.sqrt(15)) / 21
            b = 4.0 / 7 - a
            return np.array(
                [
                    [1 / 3, 1 / 3],
                    [a, a],
                    [1 - 2 * a, a],
                    [a, 1 - 2 * a],
                    [b, b],
                    [1 - 2 * b, b],
                    [b, 1 - 2 * b],
                ]
            )
        elif n_elm_gp == 12:  # exact through degree 6
            a = 0.063089014491502
            b = 0.249286745170910
            c = 0.310352451033785
            d = 0.053145049844816
            return np.array(
                [
                    [a, a],
                    [1 - 2 * a, a],
                    [a, 1 - 2 * a],
                    [b, b],
                    [1 - 2 * b, b],
                    [b, 1 - 2 * b],
                    [c, d],
                    [d, c],
                    [1 - (c + d), c],
                    [1 - (c + d), d],
                    [c, 1 - (c + d)],
                    [d, 1 - (c + d)],
                ]
            )
        elif n_elm_gp == 0:  # if n_elm_gp == 0, we take the position of the nodes
            self.xi_pg = self.xi_nd
        else:
            assert 0, (
                "Number of gauss points "
                + str(n_elm_gp)
                + " unavailable for triangle element"
            )

    def get_gp_weight(self, n_elm_gp):
        if n_elm_gp == 1:
            return np.array([1.0 / 2])
        elif n_elm_gp == 3:  # ordre exacte 2
            return np.array([1.0 / 6, 1.0 / 6, 1.0 / 6])
        elif n_elm_gp == 4:  # ordre exacte 3
            return np.array([-27.0 / 96, 25.0 / 96, 25.0 / 96, 25.0 / 96])
        elif n_elm_gp == 6:  # exact through degree 4
            w_a = 0.111690794839005
            w_b = 0.054975871827661
            return np.array([w_a, w_a, w_a, w_b, w_b, w_b])
        elif n_elm_gp == 7:  # ordre exacte 5
            AA_pg = (155.0 + np.sqrt(15)) / 2400
            BB_pg = 31.0 / 240 - AA_pg
            return np.array([9.0 / 80, AA_pg, AA_pg, AA_pg, BB_pg, BB_pg, BB_pg])
        elif n_elm_gp == 12:  # ordre exacte 6
            w1 = 0.025422453185103
            w2 = 0.058393137863189
            w3 = 0.041425537809187
            return np.array([w1, w1, w1, w2, w2, w2, w3, w3, w3, w3, w3, w3])
        else:
            assert 0, (
                "Number of gauss points "
                + str(n_elm_gp)
                + " unavailable for triangle element"
            )


class Tri3(ElementTriangle):
    name = "tri3"
    default_n_gp = 3
    n_nodes = 3

    def __init__(self, n_elm_gp=3, **kargs):
        self.xi_nd = np.c_[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.n_elm_gp = n_elm_gp
        ElementTriangle.__init__(self, n_elm_gp)

    # In the functions ShapeFunction and ShapeFunctionDerivative xi contains a list of point using reference element coordinates (xi, eta)
    # xi[:,0] -> list of values of xi for all points (gauss points in general but may be used with other points)
    # xi[:,1] -> list of values of eta for all points (gauss points in general but may be used with other points)

    def shape_function(self, xi):
        return np.c_[(1 - xi[:, 0] - xi[:, 1]), xi[:, 0], xi[:, 1]]

    def shape_function_derivative(self, xi):
        return [np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]) for x in xi]


class Tri3r(Tri3):
    name = "tri3r"
    default_n_gp = 1
    n_nodes = 3

    def shape_function(self, vec_xi):
        # return center value every where (as if n_pg = 1)
        return np.full((len(vec_xi), 3), 1 / 3)


class Tri3Bubble(Tri3):
    name = "tri3bubble"
    n_nodes = 4
    geometry_elm = Tri3

    def shape_function(self, xi):
        return np.c_[
            1 - xi[:, 0] - xi[:, 1],
            xi[:, 0],
            xi[:, 1],
            (1 - xi[:, 0] - xi[:, 1]) * xi[:, 0] * xi[:, 1],
        ]

    def shape_function_derivative(self, xi):
        return [
            np.array(
                [
                    [-1.0, 1.0, 0.0, x[1] * (1 - 2 * x[0] - x[1])],
                    [-1.0, 0.0, 1.0, x[0] * (1 - 2 * x[1] - x[0])],
                ]
            )
            for x in xi
        ]


class Tri6(ElementTriangle):
    name = "tri6"
    default_n_gp = 7
    n_nodes = 6

    def __init__(self, n_elm_gp=7, **kargs):
        self.xi_nd = np.c_[
            [0.0, 1.0, 0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 1.0, 0.0, 0.5, 0.5]
        ]
        self.n_elm_gp = n_elm_gp
        ElementTriangle.__init__(self, n_elm_gp)

    # In the functions ShapeFunction and ShapeFunctionDerivative xi contains a list of point using reference element coordinates (xi, eta)
    # xi[:,0] -> list of values of xi for all points (gauss points in general but may be used with other points)
    # xi[:,1] -> list of values of eta for all points (gauss points in general but may be used with other points)
    def shape_function(self, xi):
        return np.c_[
            (1 - xi[:, 0] - xi[:, 1]) * (1 - 2 * xi[:, 0] - 2 * xi[:, 1]),
            xi[:, 0] * (2 * xi[:, 0] - 1),
            xi[:, 1] * (2 * xi[:, 1] - 1),
            4 * xi[:, 0] * (1 - xi[:, 0] - xi[:, 1]),
            4 * xi[:, 0] * xi[:, 1],
            4 * xi[:, 1] * (1 - xi[:, 0] - xi[:, 1]),
        ]

    def shape_function_derivative(self, xi):
        return [
            np.array(
                [
                    [
                        4 * (x[0] + x[1]) - 3,
                        4 * x[0] - 1,
                        0.0,
                        4 * (1 - 2 * x[0] - x[1]),
                        4 * x[1],
                        -4 * x[1],
                    ],
                    [
                        4 * (x[0] + x[1]) - 3,
                        0.0,
                        4 * x[1] - 1,
                        -4 * x[0],
                        4 * x[0],
                        4 * (1 - x[0] - 2 * x[1]),
                    ],
                ]
            )
            for x in xi
        ]


class Tri6r(Tri6):
    name = "tri6r"
    default_n_gp = 3
    n_nodes = 6

    # Same quadratic interpolation as Tri6 with the 3-point rule, exact for
    # the stiffness of a straight-sided element.
    def __init__(self, n_elm_gp=3, **kargs):
        Tri6.__init__(self, n_elm_gp, **kargs)
