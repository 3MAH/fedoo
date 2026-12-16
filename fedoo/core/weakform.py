"""This module contains the core objects to create some weakforms"""

from copy import copy as shallow_copy

from fedoo.core.modelingspace import ModelingSpace
from fedoo.core.base import ConstitutiveLaw
from fedoo.core.time_evolution import SECOND_ORDER, normalize_time_evolution


# =======================================================================
# Class to define specific assembly instruction at the weakform level
# =======================================================================
class _AssemblyOptions:
    def __init__(self):
        self.elm_options = {None: {}}  # None for default value

    def __setitem__(self, item, value):
        # possible options :
        # * 'assume_sym' - self.assembly_options['assume_sym'] = True
        #    to accelerate assembly if the weak form may be considered as symmetric
        # * 'n_elm_gp' - set the default n_elm_gp
        # * 'mat_lumping' - matrix lumping if set to True
        # * 'elm_type' - set the default elm_type

        if isinstance(item, tuple):
            assert len(item) == 2, "item not understoond"
            self.set(item[0], value, item[1])
        else:
            self.set(item, value)  # set default value for all element

    def __getitem__(self, item):
        if isinstance(item, tuple):
            assert len(item) == 2, "item not understoond"
            return self.get(item[0], item[1])
        else:
            return self.get(item)

    def __repr__(self):
        list_str = ["default:"]
        list_str.append(str(self.elm_options[None]))

        for elm in self.elm_options:
            if elm is not None:
                list_str.append(elm + ":")
                list_str.append(str(self.elm_options[elm]))

        return "\n".join(list_str)

    def get(self, option, elm_type=None, default=None):
        assert isinstance(option, str) and (
            isinstance(elm_type, str) or elm_type is None
        ), "option and elm_type should be str"

        if elm_type in self.elm_options and option in self.elm_options[elm_type]:
            return self.elm_options[elm_type][option]
        else:
            return self.elm_options[None].get(option, default)

    def set(self, option, value, elm_type=None):
        assert isinstance(option, str) and (
            isinstance(elm_type, str) or elm_type is None
        ), "option and elm_type should be str"

        if elm_type not in self.elm_options:
            self.elm_options[elm_type] = {option: value}
        else:
            self.elm_options[elm_type][option] = value


# =======================================================================
# Base class for all weakform objects
# =======================================================================
class WeakFormBase:
    """Base class for weakforms (cf weakforms lib)."""

    __dic = {}

    #: True if the tangent matrix of the weak form depends on the time step
    #: (e.g. a rate term discretized as ``1 / dt``). The nonlinear solver then
    #: refreshes the matrix used for the prediction of an increment whose time
    #: step differs from the previous one. Declared by the weak form that
    #: holds the term, not by a sum of weak forms.
    tangent_depends_on_dt = False

    #: True if the weak form needs the start-of-increment predictor matrix
    #: even when the time step is unchanged.
    refresh_prediction_tangent = False

    def __init__(self, name="", space=None):
        assert isinstance(name, str), "An name must be a string"
        self.__name = name
        if space is None:
            space = ModelingSpace.get_active()
        elif isinstance(space, str):
            space = ModelingSpace[space]
        self.__space = space
        self.assembly_options = _AssemblyOptions()

        self.constitutivelaw = None  # no constitutivelaw by default
        self.storage = None
        self.dissipation = None
        self.time_evolution = None

        if name != "":
            WeakFormBase.__dic[self.__name] = self

    def __class_getitem__(cls, item):
        return cls.__dic[item]

    def iter_leaf(self):
        """Iterate over the leaf weakforms contained in this object."""
        yield self

    def copy(self):
        """Return a shallow copy sharing the weak form's model objects."""
        return shallow_copy(self)

    def __add__(self, wf):
        if isinstance(wf, WeakFormBase):
            return WeakFormSum([self, wf])
        else:
            return NotImplemented

    def _initialize_nlgeom(self, assembly, pb):
        if self.nlgeom is None:
            nlgeom = pb.nlgeom
        else:
            nlgeom = self.nlgeom

        if isinstance(nlgeom, bool):
            if nlgeom:
                assembly._nlgeom = "UL"
            else:
                assembly._nlgeom = False
            return
        else:
            if isinstance(nlgeom, str):
                assembly._nlgeom = nlgeom.upper()
                if assembly._nlgeom in ["UL", "TL"]:
                    return

        raise ValueError("nlgeom should be in {'TL', 'UL', True, False}")

    @staticmethod
    def sum(wf1, wf2):
        if isinstance(wf1, WeakFormBase):
            return wf1 + wf2
        else:
            return NotImplemented

    def get_weak_equation(self, assembly):
        return NotImplemented

    def get_nodal_vector(self, assembly, pb):
        """Internal nodal vector that is not a Gauss-point integral, or 0.

        Added to the residual of the weak equation, with the same sign: a
        lumped storage, for instance, acts on nodal values. The vector has one
        value per variable and node, in the global DOF order.
        """
        return 0

    def set_storage(self, storage, evolution=None):
        """Attach a time-storage weakform to this static weakform.

        Examples are mechanical inertia, heat capacity, or any matrix-like
        term that stores the state advanced by a problem-level time integrator.
        """
        self.storage = storage
        if evolution is not None:
            self.time_evolution = normalize_time_evolution(evolution)
        return self

    def get_storage(self):
        """Return the optional storage weakform for a time integrator.

        Subclasses may derive storage from their constitutive data (for
        example inertia from material density). Return ``None`` when the
        weakform has no transient storage contribution.
        """
        return self.storage

    def set_dissipation(self, dissipation=None, evolution=None, **kargs):
        """Attach a dissipative contribution.

        For mechanical weakforms, ``set_dissipation(alpha=..., beta=...)`` is
        the shorthand Rayleigh form ``C = alpha*M + beta*K``. A weakform or
        assembly can also be stored here for custom dissipation providers.

        ``evolution`` tags the weakform with a time-evolution category so a
        matching problem-level integrator picks it up; pass it when the
        weakform does not already declare ``time_evolution``.
        """
        if kargs:
            if dissipation is not None:
                raise ValueError(
                    "Pass either a dissipation object or keyword parameters, not both."
                )
            # Time providers depend on WeakFormBase; defer to avoid a cycle.
            from fedoo.time import RayleighDamping

            allowed = {"alpha", "beta"}
            unknown = set(kargs) - allowed
            if unknown:
                raise TypeError(
                    "Unknown dissipation keyword(s): " + ", ".join(sorted(unknown))
                )
            dissipation = RayleighDamping(
                alpha=kargs.get("alpha", 0.0),
                beta=kargs.get("beta", 0.0),
            )
        self.dissipation = dissipation
        if evolution is not None:
            self.time_evolution = normalize_time_evolution(evolution)
        return self

    def get_dissipation(self):
        """Return the optional dissipative provider for a time integrator."""
        return self.dissipation

    def set_inertia(self, density_or_storage):
        """Mechanical alias for ``set_storage``.

        Tags the weakform as a second-order evolution unless it already
        declares one (an existing first-order tag is preserved).
        """
        # Inertia derives from this module's WeakFormBase.
        from fedoo.weakform.inertia import Inertia

        if isinstance(density_or_storage, WeakFormBase):
            storage = density_or_storage
        else:
            storage = Inertia(density_or_storage, space=self.space)
        self.set_storage(storage)
        if self.time_evolution is None:
            self.time_evolution = SECOND_ORDER
        return self

    def set_damping(self, damping=None, **kargs):
        """Mechanical alias for ``set_dissipation``.

        Tags the weakform as a second-order evolution unless it already
        declares one (an existing first-order tag is preserved).
        """
        self.set_dissipation(damping, **kargs)
        if self.time_evolution is None:
            self.time_evolution = SECOND_ORDER
        return self

    def initialize(self, assembly, pb):
        # function called at the very begining of the resolution
        pass

    def set_start(self, assembly, pb):
        # function called at the begining of a new time increment
        # For now, used only to inform the weak form the the time step for the next increment.
        pass

    def update(self, assembly, pb):
        # function called when the problem is updated (NR loop or time increment)
        # - New initial Stress
        # - New initial Displacement
        # - Possible modification of the mesh
        # - Change in constitutive law (internal variable)
        pass

    def update_2(self, assembly, pb):
        # function called when the problem is updated (NR loop or time increment)
        # same as update but launch after the update of constitutivelaws
        pass

    def to_start(self, assembly, pb):
        # function called if the time step is reinitialized. Used to reset variables to the begining of the step
        pass

    def reset(self):
        # function called if all the problem history is reseted.
        pass

    @property
    def nvar(self):
        """Number of variables in the modeling space associated to the WeakForm."""
        return self.space.nvar

    @staticmethod
    def get_all():
        """Return the list of all weak forms."""
        return WeakFormBase.__dic

    @property
    def space(self):
        """Return the ModelingSpace associated to the WeakForm if defined."""
        return self.__space

    @property
    def name(self):
        """Return the name of the WeakForm."""
        return self.__name


# =======================================================================
# Class WeakForm to set weakform from a weak equation (DiffOp object)
# =======================================================================
class WeakForm(WeakFormBase):
    """Define a weak form from a fixed symbolic expression.

    Parameters
    ----------
    weak_equation : fedoo.core.diffop.DiffOp
        Expression that the assembly integrates over the mesh.
    name : str, optional
        Registration name of the weak form.
    space : fedoo.ModelingSpace or str, optional
        Modeling space or its registered name. Defaults to the active space.
    """

    def __init__(self, weak_equation, name="", space=None):
        WeakFormBase.__init__(self, name, space)
        self.weak_equation = weak_equation

    def get_weak_equation(self, assembly, pb):
        return self.weak_equation


# =============================================================
# simple class to update several constitutive laws at once
# =============================================================
class ListConstitutiveLaw(ConstitutiveLaw):
    """Simple class to update several constitutive laws at once."""

    def __init__(self, list_constitutivelaw, name=""):
        ConstitutiveLaw.__init__(self, name)

        self._list_constitutivelaw = set(list_constitutivelaw)  # remove duplicated cl

    def __getitem__(self, item):
        return list(self._list_constitutivelaw)[item]

    def __len__(self):
        return len(self._list_constitutivelaw)

    def __str__(self):
        return str(self._list_constitutivelaw)

    def initialize(self, assembly, pb):
        for cl in self._list_constitutivelaw:
            cl.initialize(assembly, pb)

    def update(self, assembly, pb):
        for cl in self._list_constitutivelaw:
            cl.update(assembly, pb)

    def set_start(self, assembly, pb):
        for cl in self._list_constitutivelaw:
            cl.set_start(assembly, pb)

    def to_start(self, assembly, pb):
        for cl in self._list_constitutivelaw:
            cl.to_start(assembly, pb)

    def reset(self):
        for cl in self._list_constitutivelaw:
            cl.reset()

    def copy(self):
        # function to copy a weakform at the initial state
        raise NotImplementedError()


# =============================================================
# Class that build a sum of WeakForm
# =============================================================
class WeakFormSum(WeakFormBase):
    def __init__(self, list_weakform, name=""):
        # if there is WeakFormSum object in the list, upack it in the new WeakFormSum
        if any([isinstance(wf, WeakFormSum) for wf in list_weakform]):
            l_wf = []
            for wf in list_weakform:
                if isinstance(wf, WeakFormSum):
                    l_wf.extend(wf.list_weakform)
                else:
                    l_wf.append(wf)
            list_weakform = l_wf

        assert len(set([a.space for a in list_weakform])) == 1, (
            "Sum of weakforms is possible only if all weakforms are ",
            "associated to the same modeling space",
        )
        WeakFormBase.__init__(self, name, space=list_weakform[0].space)

        if any([wf.assembly_options != {} for wf in list_weakform]):
            self.assembly_options = None
            # if assembly_options is None, the weakForm have to be splited into several sub-weakform before
            # being used in an Assembly. This is automatically done when using Assembly.create function
            # The restulting Assembly will be an AssemblySum object

        self.constitutivelaw = ListConstitutiveLaw(
            [a.constitutivelaw for a in list_weakform if a.constitutivelaw is not None]
        )
        self._list_weakform = list_weakform

    def __getitem__(self, item):
        return self._list_weakform[item]

    def iter_leaf(self):
        """Iterate over the already flattened list of weakforms."""
        yield from self._list_weakform

    @property
    def tangent_depends_on_dt(self):
        """True if the tangent of one of the weak forms depends on the time step.

        Read only: the flag is declared by the weak forms of the sum.
        """
        return any(wf.tangent_depends_on_dt for wf in self._list_weakform)

    @tangent_depends_on_dt.setter
    def tangent_depends_on_dt(self, value):
        raise AttributeError(
            "tangent_depends_on_dt cannot be set on a sum of weak forms: set it "
            "on the weak form that holds the time-dependent term."
        )

    def copy(self):
        """Return a recursive shallow copy of the weak-form sum."""
        new_weakform = shallow_copy(self)
        new_weakform._list_weakform = [wf.copy() for wf in self._list_weakform]
        new_weakform.constitutivelaw = ListConstitutiveLaw(
            [
                wf.constitutivelaw
                for wf in new_weakform._list_weakform
                if wf.constitutivelaw is not None
            ]
        )
        return new_weakform

    def __repr__(self):
        return f"fedoo.WeakFormSum({self._list_weakform})"

    def get_weak_equation(self, assembly, pb):
        Diff = 0
        self._list_mat_lumping = []

        if assembly.mesh is None:
            elm_type = None
        else:
            elm_type = assembly.mesh.elm_type

        for wf in self._list_weakform:
            Diff_wf = wf.get_weak_equation(assembly, pb)
            mat_lumping = wf.assembly_options.get(
                "mat_lumping", elm_type, False
            )  # True of False
            if Diff_wf != 0:
                self._list_mat_lumping.extend(
                    [mat_lumping for i in range(len(Diff_wf.op))]
                )  # generate a list of mat_lumping value for each elementary op
            Diff += Diff_wf
        return Diff

    def get_nodal_vector(self, assembly, pb):
        return sum(wf.get_nodal_vector(assembly, pb) for wf in self._list_weakform)

    def initialize(self, assembly, pb):
        for wf in self._list_weakform:
            wf.initialize(assembly, pb)

    def set_start(self, assembly, pb):
        for wf in self._list_weakform:
            wf.set_start(assembly, pb)

    def update(self, assembly, pb):
        for wf in self._list_weakform:
            wf.update(assembly, pb)

    def update_2(self, assembly, pb):
        for wf in self._list_weakform:
            wf.update_2(assembly, pb)

    def to_start(self, assembly, pb):
        # function called if the time step is reinitialized. Used to reset variables to the begining of the step
        for wf in self._list_weakform:
            wf.to_start(assembly, pb)

    def reset(self):
        # function called if all the problem history is reseted.
        for wf in self._list_weakform:
            wf.reset()

    @property
    def list_weakform(self):
        return self._list_weakform
