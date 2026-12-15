from fedoo.core.diffop import DiffOp


class ModelingSpace:
    """Define the coordinates and unknown fields of a weak formulation.

    A modeling space selects the spatial dimension and, for mechanics, the
    kinematic or stress assumption. It registers scalar unknowns by name and
    can group them into named vectors, such as displacement. Use
    :meth:`variable` and :meth:`derivative` to build symbolic expressions for
    the registered unknowns.

    Parameters
    ----------
    dimension : {"3D", "2D", "2Dplane", "2Dstress", "2Daxi"}
        ``"3D"`` uses ``X``, ``Y``, and ``Z``. The planar spaces use ``X``
        and ``Y``. ``"2D"`` is an alias for ``"2Dplane"`` (plane strain),
        and ``"2Dstress"`` selects plane stress. ``"2Daxi"`` uses ``X``
        for the radial coordinate and ``Y`` for the axial coordinate.
    name : str, default="Main"
        Registry name. Creating a space with the same name replaces the
        registry entry.

    Notes
    -----
    A newly created space becomes active. Weak forms use the active space at
    construction unless a space is passed explicitly. Retrieve a named space
    with ``ModelingSpace[name]`` and switch the active space with
    :meth:`make_active` or :meth:`set_active`.

    Examples
    --------
    Create a plane-stress space and define a scalar unknown and its derivative.

    >>> import fedoo as fd
    >>> space = fd.ModelingSpace("2Dstress", name="plate")
    >>> space.new_variable("U")
    >>> u = space.variable("U")
    >>> du_dx = space.derivative("U", "X")
    >>> fd.ModelingSpace["plate"].ndim
    2
    """

    # __ModelingSpace = {"Main"}
    _active = None
    __dic = {}  # dic containing all the modeling spaces

    def __init__(self, dimension, name="Main"):
        assert isinstance(
            dimension, str
        ), "The dimension value must be a string: '2D', '3D', '2Dplane' or '2Dstress'."
        if dimension == "2D":
            dimension = "2Dplane"
        assert (
            dimension == "3D"
            or dimension == "2Dplane"
            or dimension == "2Dstress"
            or dimension == "2Daxi"
        ), "Dimension must be '2D', '3D', 2Dplane', '2Dstress' or '2Daxi'"

        # Static attributs
        ModelingSpace._active = self
        ModelingSpace.__dic[name] = self

        self.__name = name

        # coordinates
        self._coordinate = {}  # dic containing all the coordinate related to the modeling space
        self._ncrd = 0

        # variables
        self._variable = {}  # attribut statique de la classe
        self._nvar = 0
        self._vector = {}  # dic of vectors containing the variable name
        self._rank_vector = {}  # dict of vectors containing the var rank

        # dimension
        if dimension == "2D":
            dimension = "2Dplane"
        self._dimension = dimension

        self.new_coordinate("X")
        self.new_coordinate("Y")

        if dimension == "3D":
            self.__ndim = 3
            self.new_coordinate("Z")
        if dimension in ["2Dplane", "2Dstress", "2Daxi"]:
            self.__ndim = 2

    def __class_getitem__(cls, item):
        return cls.__dic[item]

    def get_dimension(self):
        """Return the normalized space type (``3D``, ``2Dplane``, ``2Dstress``, or ``2Daxi``)."""
        return self._dimension

    @property
    def is_axisymmetric(self):
        """True if this ModelingSpace uses the 2Daxi axisymmetric assumption."""
        return self._dimension == "2Daxi"

    def make_active(self):
        """Define the modeling space as the active ModelingSpace."""
        ModelingSpace._active = self

    @staticmethod
    def set_active(name):
        """Set the active modeling space by name or by passing the space itself."""
        if isinstance(name, ModelingSpace):
            ModelingSpace._active = name
        elif name in ModelingSpace.__dic:
            ModelingSpace._active = ModelingSpace.__dic[name]
        else:
            raise NameError("{} is not a valid ModelingSpace".format(name))

    @staticmethod
    def get_active():
        """Return the active ModelingSpace."""
        assert (
            ModelingSpace._active is not None
        ), "You must define a ModelingSpace for your problem."
        return ModelingSpace._active

    @staticmethod
    def get_all():
        """Return a dict containing all the defined ModelingSpace"""
        return ModelingSpace.__dic

    @property
    def ndim(self):
        """Return the number of dimensions."""
        return self.__ndim

    @property
    def name(self):
        """Return the name of the ModelingSpace."""
        return self.__name

    # ===================================================
    # Methods related to Coordinates
    # ===================================================
    def new_coordinate(self, name):
        """Create a new coordinate with the given name."""
        assert isinstance(name, str), "The coordinte name must be a string"

        if name not in self._coordinate.keys():
            self._coordinate[name] = self._ncrd
            self._ncrd += 1

    def coordinate_rank(self, name):
        """Return the rank (int id) of the coordinate name"""
        if name not in self._coordinate.keys():
            assert 0, "the coordinate name " + str(name) + " does not exist"
        return self._coordinate[name]

    def coordinate_name(self, rank):
        """
        Return the rank (int) of a coordinate associated to a given name (str)
        """
        return list(self._coordinate.keys())[list(self._variable.values()).index(rank)]

    def list_coordinates(self):
        """Return a view of the registered coordinate names."""
        return self._coordinate.keys()

    @property
    def ncrd(self):
        """Return the number of coordinates defined in the ModelingSpace"""
        return self._ncrd

    # ===================================================
    # Methods related to Varibale
    # ===================================================
    def new_variable(self, name):
        """Register a scalar unknown by name and assign it a zero-based rank."""
        assert isinstance(name, str), "The variable must be a string"
        assert name[:2] != "__", "Names of variable should not begin by '__'"

        if name not in self._variable.keys():
            self._variable[name] = self._nvar
            self._nvar += 1

    def variable_alias(self, alias_name, var_name):
        """Create an alias of an existing variable."""
        assert isinstance(var_name, str), "The variable must be a string"
        assert alias_name[:2] != "__", "Names of variable should not begin by '__'"

        self._variable[alias_name] = self.variable_rank(var_name)

    def variable_rank(self, name):
        """
        Return the rank (int) of a variable associated to a given name (str)
        """
        # if name == "Global":  # to get virtual dof
        #     return self._nvar
        if name not in self._variable.keys():
            assert 0, "the variable " + str(name) + " does not exist"
        return self._variable[name]

    def variable_name(self, rank):
        """
        Return the name of the variable associated to a given rank
        """
        # as dict keep insertion order since python 3.7, this function
        # should never returned an alias name
        return list(self._variable.keys())[list(self._variable.values()).index(rank)]

    def new_vector(self, name, list_variables):
        """Group existing scalar unknowns into a named vector.

        Pass the component names in their intended order. For a spatial
        vector, use ``X``, ``Y`` and, in 3D, ``Z`` component order.
        """
        self._vector[name] = list_variables
        self._rank_vector[name] = [self.variable_rank(var) for var in list_variables]

    def get_vector(self, name):
        """Return the component names of the given vector."""
        return self._vector[name]

    def get_rank_vector(self, name):
        """Return the component ranks of the given vector."""
        return self._rank_vector[name]

    @property
    def nvar(self):
        """Return the number of variables defined in the ModelingSpace"""
        return self._nvar

    def list_variables(self):
        """Return a view of the registered variable names, including aliases."""
        return self._variable.keys()

    def list_vectors(self):
        """Return a view of the registered vector names."""
        return self._vector.keys()

    def derivative(self, u, x=0, ordre=1, decentrement=0, vir=0):
        """Create a symbolic derivative of a registered unknown.

        Parameters
        ----------
        u : str or int
            Name or zero-based rank of the unknown.
        x : str or int, default=0
            Name or zero-based rank of the coordinate of differentiation.
            The default selects ``X``.
        ordre : int, default=1
            Derivative order. Use :meth:`variable` for an undifferentiated
            unknown.
        decentrement : int, default=0
            Stencil offset for finite differences.
        vir : bool, default=False
            Place the derivative on the test-function side if true. You can
            also use :attr:`~fedoo.core.diffop.DiffOp.virtual` to swap sides.

        Returns
        -------
        fedoo.core.diffop.DiffOp
            Symbolic derivative used to build a weak form.
        """
        if isinstance(u, str):
            u_rank = self.variable_rank(u)
        elif isinstance(u, int):
            u_rank = u
            u = self.variable_name(u)

        if isinstance(x, str):
            x = self.coordinate_rank(x)
        return DiffOp(u_rank, x, ordre, decentrement, vir, u)

    def variable(self, u):
        """Return the undifferentiated unknown as a :class:`~fedoo.core.diffop.DiffOp`.

        Pass the variable name or its zero-based rank. Use ``.virtual`` on
        the result to obtain the corresponding test function.
        """
        if isinstance(u, str):
            u_rank = self.variable_rank(u)
        elif isinstance(u, int):
            u_rank = u
            u = self.variable_name(u)
        return DiffOp(u_rank, u_name=u)

    # ===================================================
    # build usefull list of operators
    # ===================================================
    def op_grad_u(self):
        if self.ndim == 3:
            return [
                [self.derivative(namevar, namecoord) for namecoord in ["X", "Y", "Z"]]
                for namevar in ["DispX", "DispY", "DispZ"]
            ]
        else:
            return [
                [self.derivative(namevar, namecoord) for namecoord in ["X", "Y"]] + [0]
                for namevar in ["DispX", "DispY"]
            ] + [[0, 0, 0]]

    def op_div(self, vec_name):
        """Return a DiffOp containing the divergence of the given vector."""
        if self.ndim == 3:
            return [
                self.derivative(var, crd)
                for var, crd in zip(self._vector[vec_name], ("X", "Y", "Z"))
            ]
        elif self.ndim == 2:
            return [
                self.derivative(var, crd)
                for var, crd in zip(self._vector[vec_name], ("X", "Y"))
            ]
        elif self.ndim == 1:
            return [
                self.derivative(var, crd)
                for var, crd in zip(self._vector[vec_name], ("X"))
            ]

    def op_div_u(self):
        if self.ndim == 3:
            return (
                self.derivative("DispX", "X")
                + self.derivative("DispY", "Y")
                + self.derivative("DispZ", "Z")
            )
        else:
            return self.derivative("DispX", "X") + self.derivative("DispY", "Y")

    def op_strain(self, InitialGradDisp=None):
        """Symbolic strain operator as a list of six DiffOps.

        The returned 6-vector follows the slot ordering documented on
        :class:`fedoo.core.mechanical3d.Mechanical3D`. In 2D regimes
        slot 2 is set to 0 here; for ``2Daxi`` problems the hoop term
        ``eps[2] = u_r / r`` is patched in by each mechanical weakform's
        ``get_weak_equation`` (see e.g. ``StressEquilibrium``) using
        ``assembly.sv["_R_gausspoints"]``. In 2D plane strain / plane
        stress slot 2 stays 0.

        Note for plane stress (``2Dstress``): the symbolic slot 2 is 0
        (kinematic zero), but the constitutive law may compute a
        nonzero out-of-plane ε_zz when enforcing the plane-stress
        condition σ_zz = 0. Post-processed strain output from such a
        law is therefore not guaranteed to have slot 2 = 0.
        """
        # InitialGradDisp = StrainOperator.__InitialGradDisp

        if (InitialGradDisp is None) or (
            isinstance(InitialGradDisp, (float, int)) and InitialGradDisp == 0
        ):
            du_dx = self.derivative("DispX", "X")
            dv_dy = self.derivative("DispY", "Y")
            du_dy = self.derivative("DispX", "Y")
            dv_dx = self.derivative("DispY", "X")

            if self.ndim == 2:
                eps = [du_dx, dv_dy, 0, du_dy + dv_dx, 0, 0]

            else:  # assume ndim == 3
                dw_dz = self.derivative("DispZ", "Z")
                du_dz = self.derivative("DispX", "Z")
                dv_dz = self.derivative("DispY", "Z")
                dw_dx = self.derivative("DispZ", "X")
                dw_dy = self.derivative("DispZ", "Y")
                eps = [
                    du_dx,
                    dv_dy,
                    dw_dz,
                    du_dy + dv_dx,
                    du_dz + dw_dx,
                    dv_dz + dw_dy,
                ]

        else:
            GradOperator = self.op_grad_u()
            if self.ndim == 2:
                eps = [
                    GradOperator[i][i]
                    + sum(
                        [GradOperator[k][i] * InitialGradDisp[k][i] for k in range(2)]
                    )
                    for i in range(2)
                ]
                eps += [0]
                eps += [
                    GradOperator[0][1]
                    + GradOperator[1][0]
                    + sum(
                        [
                            GradOperator[k][0] * InitialGradDisp[k][1]
                            + GradOperator[k][1] * InitialGradDisp[k][0]
                            for k in range(2)
                        ]
                    )
                ]
                eps += [0, 0]

            else:
                eps = [
                    GradOperator[i][i]
                    + sum(
                        [GradOperator[k][i] * InitialGradDisp[k][i] for k in range(3)]
                    )
                    for i in range(3)
                ]
                eps += [
                    GradOperator[0][1]
                    + GradOperator[1][0]
                    + sum(
                        [
                            GradOperator[k][0] * InitialGradDisp[k][1]
                            + GradOperator[k][1] * InitialGradDisp[k][0]
                            for k in range(3)
                        ]
                    )
                ]
                eps += [
                    GradOperator[0][2]
                    + GradOperator[2][0]
                    + sum(
                        [
                            GradOperator[k][0] * InitialGradDisp[k][2]
                            + GradOperator[k][2] * InitialGradDisp[k][0]
                            for k in range(3)
                        ]
                    )
                ]
                eps += [
                    GradOperator[1][2]
                    + GradOperator[2][1]
                    + sum(
                        [
                            GradOperator[k][1] * InitialGradDisp[k][2]
                            + GradOperator[k][2] * InitialGradDisp[k][1]
                            for k in range(3)
                        ]
                    )
                ]

        return eps

    def op_beam_strain(self):
        epsX = self.derivative("DispX", "X")  # dérivée en repère locale
        xsiZ = self.derivative("RotZ", "X")  # flexion autour de Z
        gammaY = self.derivative("DispY", "X") - self.variable("RotZ")  # shear/Y

        if self.__ndim == 2:
            eps = [epsX, gammaY, 0, 0, 0, xsiZ]

        else:  # assume ndim == 3
            xsiX = self.derivative("RotX", "X")  # torsion autour de X
            xsiY = self.derivative("RotY", "X")  # flexion autour de Y
            gammaZ = self.derivative("DispZ", "X") + self.variable("RotY")  # shear/Z

            eps = [epsX, gammaY, gammaZ, xsiX, xsiY, xsiZ]

        return eps

    def op_disp(self):
        if self.__ndim == 2:
            return [self.variable("DispX"), self.variable("DispY")]
        else:
            return [
                self.variable("DispX"),
                self.variable("DispY"),
                self.variable("DispZ"),
            ]


if __name__ == "__main__":
    space = ModelingSpace("3D", name="my space")
    print(ModelingSpace.get_active().name)
    another_space = ModelingSpace("2Dplane")
    print(ModelingSpace.get_all())
    print(ModelingSpace.get_active().ndim)
    print(ModelingSpace["my space"].ndim)
