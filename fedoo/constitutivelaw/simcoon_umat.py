# derive de ConstitutiveLaw
# compatible with the simcoon strain and stress notation

from fedoo.core.base import InvalidKinematicStateError
from fedoo.core.mechanical3d import MechanicalUMAT, _constitutive_corate
import simcoon as sim

_CORATE_CODES = {
    "jaumann": 0,
    "gn": 1,
    "green_naghdi": 1,
    "log": 2,
    "log_inc": 2,
    "log_r": 3,
    "log_r_inc": 3,
}


class Simcoon(MechanicalUMAT):
    """Constitutive laws from the simcoon library.

    The constitutive Law should be associated with
    :mod:`fedoo.weakform.StressEquilibrium`

    Parameters
    ----------
    umat_name: str
        Name of the constitutive law: a 5-letter simcoon name, or ``NAME_closed``
        for the dedicated kernel simcoon keeps next to its modular default
        (``EPICP_closed``, ``ZENER_closed``...; same props and statev layout).
    props: numpy.array
        The constitive laws properties
    tangent_mode : int or "auto", optional
        Tangent operator requested from the Simcoon UMAT (simcoon >= 2.0
        numbering):

        * ``0``: elastic operator (no tangent assembly, :math:`L_t = L`).
        * ``1``: continuum tangent.
        * ``2``: algorithmic (consistent) tangent of the integrator that ran.
          This is the simcoon default.
        * ``"auto"`` (default): the nonlinear solver chooses at each Newton
          iteration. Each increment starts with the continuum tangent, which
          is robust on a large step, and switches to the algorithmic one once
          the residual has dropped by the ``auto_tangent_switch_ratio`` of
          :meth:`fedoo.problem.NonLinear.set_nr_criterion` (quadratic
          convergence near the solution), or when it stalls. An increment
          retried after a failure starts with the algorithmic tangent. Outside
          a nonlinear solver, ``"auto"`` requests the continuum tangent.

        Simcoon 2.3 no longer accepts ``tangent_mode=3``: the integration
        algorithm is selected with ``integrator``, not with a tangent mode.

        Modes 0 to 2 integrate the law with the same return mapping and only
        change the tangent. Simcoon versions before 2.0 used another
        numbering (``0`` continuum, ``1`` algorithmic): a script written for
        them must be renumbered. The attribute ``tangent_mode`` can also be
        changed after construction. The default ``None`` selects ``"auto"``,
        whatever the integrator. Before fedoo 1.3 it selected ``1`` unless
        ``integrator="closest_point"`` was given, so that the unified SMA
        laws, which simcoon integrates with the closest point by default,
        got the continuum tangent of that integrator.
    name : str
        The name of the constitutive law
    umat : callable, optional
        Batch evaluator with the signature of ``simcoon.umat``. By default
        each material update uses Simcoon's native evaluator.
    ncp : {"fischer_burmeister", "min"}, default="fischer_burmeister"
        Complementarity function of the local return mapping, forwarded to
        :func:`simcoon.umat`. ``"min"`` is the classic step on a single
        surface with a Fischer-Burmeister fallback. Simcoon only accepts it
        for the laws that read it and raises a ``ValueError`` otherwise. The
        set of laws depends on the simcoon version: ``EPICP``, ``EPKCP`` and
        modular materials without an Armstrong-Frederick back stress, under
        the cutting plane only, in simcoon 2.3; every law served by the
        modular engine under both integrators from simcoon 2.4 (the cutting
        plane still refuses it with an Armstrong-Frederick back stress, the
        closest point takes it).
    integrator : {None, "default", "cutting_plane", "closest_point"}, default=None
        Local integrator of the laws with a return mapping, forwarded to
        :func:`simcoon.umat` when given. ``None`` keeps simcoon's default:
        the cutting plane up to simcoon 2.4, the law's own from simcoon 2.5
        (``"default"``: the closest point for the unified SMA laws SMADI,
        SMADC, SMAAI, SMAAC, SMRDI, SMRDC, SMRAI, SMRAC, the cutting plane for
        every other law). ``"closest_point"`` is a backward-Euler update
        with its own operators; simcoon raises a ``ValueError`` at
        the first call of a law without a closest-point update (every name
        the modular engine serves has one; a dedicated kernel that keeps its
        own algorithm, such as ``ZENER_closed``, has none).

    ``ncp`` and ``integrator`` are keyword-only and are also attributes that
    can be changed after construction.

    Alternative constructor
    -----------------------
    :meth:`from_modular` builds the same Fedoo wrapper from a
    :class:`simcoon.modular.ModularMaterial`. The configuration supplies its
    own flattened properties and state-variable count::

        from simcoon.modular import elastic_model

        configuration = elastic_model(E=210000.0, nu=0.3)
        material = Simcoon.from_modular(configuration, name="steel")

    The regular constructor is
    ``Simcoon(umat_name, props, tangent_mode=None, name="", *, ncp=...,
    integrator=..., umat=None)``. ``name`` is the fourth positional argument: scripts
    written for the historical ``Simcoon(umat_name, props, name)`` order must
    pass it as ``name=...``.

    Notes
    -----
    UMAT compatibility with the ``2Daxi`` ModelingSpace:

    * **Isotropic UMATs** (e.g. ``ELI``, ``NEOH``, ``MOON``, ``EPICP`` J2
      plasticity): supported. Hooke's response and J2 invariants are
      invariant under the slot remapping fedoo applies in 2Daxi
      (cf. :class:`fedoo.core.mechanical3d.Mechanical3D`).

    * **Orthotropic / anisotropic UMATs** (e.g. ``ELIO``, composite
      Mori-Tanaka, anisotropic damage / plasticity): user-supplied
      material direction "3" is silently the **hoop** direction in
      2Daxi (because slot 2 of the 6-vector carries ε_θθ). Define the
      stiffness / hardening parameters with this convention or the
      response will not match the intended material orientation.

    * Hyperelastic laws (those with ``_Lt_from_F = True``) run in plane
      stress (``2Dstress``) or uniaxial stress (``1Dstress``) only when
      simcoon condenses the state itself, which fedoo asks through
      ``simcoon.condensation_serves``; otherwise a ``NotImplementedError`` is
      raised. Unsupported reduced states are refused for strain-driven laws
      as well. They remain compatible with 2Daxi at
      finite strain provided the F[θθ] = r/R fix is in effect (see
      :func:`fedoo.weakform.stress_equilibrium._comp_grad_disp`).

    * A modular material uses the ``MODUL`` UMAT. Under ``nlgeom="UL"`` it
      requires the ``log_R`` rate, the default. Small-strain analyses are
      unaffected.

    * In plane stress (``2Dstress`` ModelingSpace, shell thickness points)
      simcoon runs the 3D law and solves the out-of-plane strain that makes
      the out-of-plane stress vanish. The returned tangent is already
      condensed, and the solved strain is stored in the out-of-plane
      components of ``assembly.sv["Strain"]`` (thickness strain).

    * Under ``nlgeom="TL"`` the laws run the total formulation: they are fed
      the material logarithmic strain ln U and work on the stress T dual to
      it (see :attr:`fedoo.weakform.StressEquilibrium.kinematic_form`).
    """

    supports_tangent_output = True

    @property
    def supports_total_formulation(self):
        """Whether simcoon serves this law under the total formulation.

        simcoon answers: its log-strain boxes, the modular material among them,
        and the hyperelastic kernels built on F are served; the rate law and the
        small-strain-only laws are not.
        """
        return bool(sim.total_formulation_serves(self.umat_name))

    def _serves_reduced_state(self, ndi, assembly=None):
        """Whether simcoon condenses the reduced state ``ndi`` for this law.

        The question is asked for the formulation the law is run with on
        ``assembly``: simcoon validates a condensed state per kinematic form,
        and a law served in rate form may not be under the total formulation.
        """
        total = assembly is not None and _constitutive_corate(assembly) is None
        if ndi == 3:
            return True
        options = {"kinematic_form": "total"} if total else {}
        return bool(sim.condensation_serves(self.umat_name, ndi, **options))

    @property
    def manages_material_frame(self):
        """Hyperelastic kernels built from F (``_Lt_from_F``) are objective by construction
        and keep the initial material basis. Other Simcoon UMATs transport material history
        through DR and return the corotational box tangent d(tau_hat)/dD, but ``sim.umat``
        does not convect their material axes. Fedoo runs them in the frame that follows the
        material.
        """
        return self._Lt_from_F

    _ISOTROPIC_UMATS = {
        "ELISO",
        "EPICP",
        "EPJCK",
        "EPKCP",
        "EPCHA",
        "ZENER",
        "ZENNK",
        "PRONK",
        "NEOHC",
        "MOORI",
        "YEOHH",
        "ISHAH",
        "GETHH",
        "SWANH",
    }

    @classmethod
    def from_modular(
        cls,
        modular_material,
        tangent_mode=None,
        name="",
        *,
        ncp="fischer_burmeister",
        integrator=None,
        umat=None,
    ):
        """Build a Simcoon law from a modular material configuration.

        Parameters
        ----------
        modular_material : simcoon.modular.ModularMaterial
            Composable Simcoon material containing an elasticity block and
            zero or more inelastic mechanisms.
        tangent_mode : int or "auto", optional
            Tangent operator requested from the Simcoon ``MODUL`` UMAT: ``0``
            elastic, ``1`` continuum, ``2`` algorithmic, ``"auto"`` (default)
            chosen by the nonlinear solver. See :class:`Simcoon`.
        name : str, optional
            Fedoo constitutive-law registration name.
        umat : callable, optional
            Batch evaluator for the MODUL law. See :class:`Simcoon`.
        ncp, integrator : str, optional
            Complementarity function and local integrator of the return
            mapping. See :class:`Simcoon`.

        Returns
        -------
        Simcoon
            A law dispatched through Simcoon's ``MODUL`` UMAT.

        Notes
        -----
        Under finite strain, use ``corate="log_R"`` (or ``"log_R_inc"``)
        in the associated stress-equilibrium weakform. This is required by
        Simcoon's modular Hencky formulation.
        """
        try:
            from simcoon import modular
        except ImportError as error:
            raise ImportError(
                "Simcoon modular materials require simcoon.modular"
            ) from error

        if not isinstance(modular_material, modular.ModularMaterial):
            raise TypeError(
                "modular_material must be a simcoon.modular.ModularMaterial"
            )

        props_label, statev_label = cls._get_modular_labels(modular_material, modular)
        material = cls.__new__(cls)
        MechanicalUMAT.__init__(
            material,
            umat=umat,
            props=modular_material.props,
            n_statev=modular_material.nstatev,
            props_label=props_label,
            statev_label=statev_label,
            is_isotropic=cls._is_modular_isotropic(modular_material, modular),
            tangent_mode=cls._default_tangent_mode(tangent_mode, integrator),
            name=name,
        )
        material.ncp = ncp
        material.integrator = integrator
        material.umat_name = "MODUL"
        material.modular_material = modular_material
        material.required_corate = ("log_r", "log_r_inc")
        return material

    @staticmethod
    def _is_modular_isotropic(modular_material, modular):
        if not isinstance(modular_material.elasticity, modular.IsotropicElasticity):
            return False
        anisotropic_yields = (
            modular.HillYield,
            modular.DFAYield,
            modular.AnisotropicYield,
        )
        return not any(
            isinstance(mechanism, modular.Plasticity)
            and isinstance(mechanism.yield_criterion, anisotropic_yields)
            for mechanism in modular_material.mechanisms
        )

    @staticmethod
    def _get_modular_labels(modular_material, modular):
        """Generate collision-free labels for flattened modular data."""
        props_label = {}
        prop_index = 0

        def add_props(prefix, names):
            nonlocal prop_index
            for label in names:
                props_label[f"{prefix}.{label}"] = prop_index
                prop_index += 1

        add_props("elasticity", ["type"])
        elasticity = modular_material.elasticity
        if isinstance(elasticity, modular.IsotropicElasticity):
            elastic_names = ["convention", "C1", "C2", "alpha"]
        elif isinstance(elasticity, modular.CubicElasticity):
            elastic_names = ["convention", "C1", "C2", "C3", "alpha"]
        elif isinstance(elasticity, modular.TransverseIsotropicElasticity):
            elastic_names = [
                "convention",
                "EL",
                "ET",
                "nuTL",
                "nuTT",
                "GLT",
                "alpha_L",
                "alpha_T",
                "axis",
            ]
        elif isinstance(elasticity, modular.OrthotropicElasticity):
            elastic_names = [
                "convention",
                "C1",
                "C2",
                "C3",
                "C4",
                "C5",
                "C6",
                "C7",
                "C8",
                "C9",
                "alpha1",
                "alpha2",
                "alpha3",
            ]
        else:
            raise TypeError(
                f"unsupported modular elasticity {type(elasticity).__name__!r}"
            )
        add_props("elasticity", elastic_names)
        add_props("mechanisms", ["count"])

        statev_label = {"T_init": 0}
        state_index = 1
        for mechanism_index, mechanism in enumerate(modular_material.mechanisms):
            prefix = f"mechanism_{mechanism_index}"
            add_props(prefix, ["type"])

            if isinstance(mechanism, modular.Plasticity):
                add_props(
                    prefix,
                    [
                        "yield_type",
                        "isotropic_hardening_type",
                        "kinematic_hardening_type",
                        "n_isotropic_terms",
                        "n_kinematic_terms",
                        "sigma_Y",
                    ],
                )
                yield_names = {
                    modular.VonMisesYield: [],
                    modular.TrescaYield: [],
                    modular.DruckerYield: ["b", "n"],
                    modular.HillYield: ["F", "G", "H", "L", "M", "N"],
                    modular.DFAYield: ["F", "G", "H", "L", "M", "N", "K"],
                    modular.AnisotropicYield: [
                        "P11",
                        "P22",
                        "P33",
                        "P12",
                        "P13",
                        "P23",
                        "P44",
                        "P55",
                        "P66",
                    ],
                }
                add_props(
                    f"{prefix}.yield",
                    yield_names[type(mechanism.yield_criterion)],
                )

                hardening = mechanism.isotropic_hardening
                if isinstance(hardening, modular.NoIsotropicHardening):
                    hardening_names = []
                elif isinstance(hardening, modular.LinearIsotropicHardening):
                    hardening_names = ["H"]
                elif isinstance(hardening, modular.PowerLawHardening):
                    hardening_names = ["k", "m"]
                elif isinstance(hardening, modular.VoceHardening):
                    hardening_names = ["Q", "b"]
                elif isinstance(hardening, modular.CombinedVoceHardening):
                    hardening_names = [
                        component
                        for index in range(len(hardening.terms))
                        for component in (f"Q_{index}", f"b_{index}")
                    ]
                else:
                    raise TypeError(
                        "unsupported modular isotropic hardening "
                        f"{type(hardening).__name__!r}"
                    )
                add_props(f"{prefix}.isotropic_hardening", hardening_names)

                hardening = mechanism.kinematic_hardening
                if isinstance(hardening, modular.NoKinematicHardening):
                    hardening_names = []
                elif isinstance(hardening, modular.PragerHardening):
                    hardening_names = ["C"]
                elif isinstance(hardening, modular.ArmstrongFrederickHardening):
                    hardening_names = ["C", "D"]
                elif isinstance(hardening, modular.ChabocheHardening):
                    hardening_names = [
                        component
                        for index in range(len(hardening.terms))
                        for component in (f"C_{index}", f"D_{index}")
                    ]
                else:
                    raise TypeError(
                        "unsupported modular kinematic hardening "
                        f"{type(hardening).__name__!r}"
                    )
                add_props(f"{prefix}.kinematic_hardening", hardening_names)

                statev_label[f"{prefix}.p"] = state_index
                state_index += 1
                statev_label[f"{prefix}.EP"] = slice(state_index, state_index + 6)
                state_index += 6
                for index in range(mechanism.kinematic_hardening.num_backstresses):
                    statev_label[f"{prefix}.a_{index}"] = slice(
                        state_index, state_index + 6
                    )
                    state_index += 6

            elif isinstance(mechanism, modular.Viscoelasticity):
                add_props(prefix, ["n_prony"])
                add_props(
                    f"{prefix}.prony",
                    [
                        component
                        for index in range(len(mechanism.terms))
                        for component in (
                            f"E_{index}",
                            f"nu_{index}",
                            f"etaB_{index}",
                            f"etaS_{index}",
                        )
                    ],
                )
                for index in range(len(mechanism.terms)):
                    statev_label[f"{prefix}.v_{index}"] = state_index
                    state_index += 1
                    statev_label[f"{prefix}.EV_{index}"] = slice(
                        state_index, state_index + 6
                    )
                    state_index += 6

            elif isinstance(mechanism, modular.Damage):
                damage_names = ["damage_type", "Y_0", "Y_c"]
                if mechanism.damage_type == modular.DamageType.EXPONENTIAL:
                    damage_names.append("A")
                elif mechanism.damage_type == modular.DamageType.POWER_LAW:
                    damage_names.append("n")
                elif mechanism.damage_type == modular.DamageType.WEIBULL:
                    damage_names.extend(["A", "n"])
                add_props(prefix, damage_names)
                statev_label[f"{prefix}.D"] = state_index
                state_index += 1
                statev_label[f"{prefix}.Y_max"] = state_index
                state_index += 1
            else:
                raise TypeError(
                    f"unsupported modular mechanism {type(mechanism).__name__!r}"
                )

        if prop_index != modular_material.nprops:
            raise RuntimeError(
                "generated modular property labels do not match the Simcoon "
                f"property layout ({prop_index} != {modular_material.nprops})"
            )
        if state_index != modular_material.nstatev:
            raise RuntimeError(
                "generated modular state labels do not match the Simcoon "
                f"state layout ({state_index} != {modular_material.nstatev})"
            )
        return props_label, statev_label

    @staticmethod
    def _default_tangent_mode(tangent_mode, integrator):
        """Resolve ``tangent_mode=None`` to ``"auto"``.

        ``integrator`` is not read: the algorithmic operator is the consistent
        one whichever integrator ran, including the law's own under ``None``
        (the closest point for the unified SMA laws).
        """
        del integrator
        return "auto" if tangent_mode is None else tangent_mode

    @property
    def supports_automatic_tangent(self):
        """True when the solver chooses the tangent (``tangent_mode="auto"``)."""
        return isinstance(self.tangent_mode, str) and self.tangent_mode == "auto"

    def _tangent_mode_for(self, assembly):
        """Resolve ``"auto"``: algorithmic (``2``) once the solver has
        switched ``assembly`` to the consistent tangent, continuum (``1``)
        otherwise."""
        if not self.supports_automatic_tangent:
            return self.tangent_mode
        return 2 if getattr(assembly, "_automatic_consistent_tangent", False) else 1

    def __init__(
        self,
        umat_name,
        props,
        tangent_mode=None,
        name="",
        *,
        ncp="fischer_burmeister",
        integrator=None,
        umat=None,
    ):
        # props is a nparray containing all the material variables
        # nstatev is a nparray containing all the material variables
        MechanicalUMAT.__init__(
            self,
            umat=umat,
            props=props,
            tangent_mode=self._default_tangent_mode(tangent_mode, integrator),
            name=name,
        )
        self.ncp = ncp
        self.integrator = integrator
        # self._statev_initial = statev #statev may be an int or an array
        # self.__useElasticModulus = True ??

        # self.__currentGradDisp = self.__initialGradDisp = 0

        # ndi = nshr = 3 #compute the 3D constitutive law even for 2D law
        self.umat_name = umat_name
        # the props / statev layout of a _closed name (simcoon >= 2.4, the dedicated kernel kept
        # next to the modular default) is the one of its plain name
        layout = umat_name[:-7] if umat_name.endswith("_closed") else umat_name
        self.is_isotropic = layout in self._ISOTROPIC_UMATS
        # MechanicalUMAT retains the historical defaults: cache the elastic
        # tangent and request Simcoon's continuum tangent (mode 1).

        # _Lt_from_F attribute is set to True if the tangent matrix is related
        # to F instead of log epsilon, ie for hyper elastic materials
        if layout == "ELISO":
            self.n_statev = 1
            self.props_label = {"E": 0, "nu": 1, "alpha": 2}
            self.statev_label = {"T": 0}
        elif layout == "ELIST":
            self.n_statev = 1
            self.props_label = {
                "axis": 0,
                "EL": 1,
                "ET": 2,
                "nuTL": 3,
                "nuTT": 4,
                "GLT": 5,
                "alphaL": 6,
                "alphaT": 7,
            }
            self.statev_label = {"T": 0}
        elif layout == "ELORT":
            self.n_statev = 1
            self.props_label = {
                "Ex": 0,
                "Ey": 1,
                "Ez": 2,
                "nuxy": 3,
                "nuxz": 4,
                "nuyz": 5,
                "Gxy": 6,
                "Gxz": 7,
                "Gyz": 8,
                "alphax": 9,
                "alphay": 10,
                "alphaz": 11,
            }
            self.statev_label = {"T": 0}
        elif layout == "EPICP":
            self.n_statev = 8
            self.props_label = {
                "E": 0,
                "nu": 1,
                "alpha": 2,
                "sigmaY": 3,
                "k": 4,
                "m": 5,
            }  # powerlaw sigma_e = sigmaY + k * eps_p^m
            self.statev_label = {"T": 0, "P": 1, "EP": slice(2, 8)}
        elif layout == "EPJCK":
            self.n_statev = 9
            self.props_label = {
                "E": 0,
                "nu": 1,
                "alpha": 2,
                "A": 3,
                "B": 4,
                "n": 5,
                "C": 6,
                "edot0": 7,
                "m": 8,
                "T_ref": 9,
                "T_melt": 10,
            }  # Johnson-Cook: (A + B p^n)(1 + C ln(pdot/edot0))(1 - T*^m)
            self.statev_label = {"T": 0, "P": 1, "EP": slice(2, 8), "PDOT": 8}
        elif layout == "EPKCP":
            self.n_statev = 14
            self.props_label = {
                "E": 0,
                "nu": 1,
                "alpha": 2,
                "sigmaY": 3,
                "K": 4,
                "m": 5,
                "h": 6,
            }
            # powerlaw sigma_e = sigmaY + k * eps_p^m -
            # h=linear kinematical hardening
            self.statev_label = {
                "T": 0,
                "P": 1,
                "EP": slice(2, 8),
                "X": slice(8, 14),
            }  # X=backstress
        elif layout == "EPCHA":
            self.n_statev = 33
            self.props_label = {
                "E": 0,
                "nu": 1,
                "alpha": 2,
                "sigmaY": 3,
                "Q": 4,
                "b": 5,
                "C_1": 6,
                "D_1": 7,
                "C_2": 8,
                "D_2": 9,
            }
            self.statev_label = {
                "T": 0,
                "P": 1,
                "EP": slice(2, 8),
                "a1": slice(8, 14),
                "a2": slice(14, 20),
                "X1": slice(20, 26),
                "X2": slice(26, 32),
                "Hp": 33,
            }
        elif layout == "EPHIL":
            self.n_statev = 8
            self.props_label = {
                "E": 0,
                "nu": 1,
                "alpha": 2,
                "sigmaY": 3,
                "K": 4,
                "m": 5,
                "F_hill": 6,
                "G_hill": 7,
                "H_hill": 8,
                "L_hill": 9,
                "M_hill": 10,
                "N_hill": 11,
            }
            self.statev_label = {"T": 0, "P": 1, "EP": slice(2, 8)}
        elif layout == "EPHAC":
            self.n_statev = 33
            self.props_label = {
                "E": 0,
                "nu": 1,
                "G": 2,
                "alpha": 3,
                "sigmaY": 4,
                "Q": 5,
                "b": 6,
                "C_1": 7,
                "D_1": 8,
                "C_2": 9,
                "D_2": 10,
                "F_hill": 11,
                "G_hill": 12,
                "H_hill": 13,
                "L_hill": 14,
                "M_hill": 15,
                "N_hill": 16,
            }
            self.statev_label = {
                "T": 0,
                "P": 1,
                "EP": slice(2, 8),
                "a1": slice(8, 14),
                "a2": slice(14, 20),
                "X1": slice(20, 26),
                "X2": slice(26, 32),
                "Hp": 33,
            }
        elif layout == "EPANI":
            self.n_statev = 33
            self.props_label = {
                "E": 0,
                "nu": 1,
                "G": 2,
                "alpha": 3,
                "sigmaY": 4,
                "Q": 5,
                "b": 6,
                "C_1": 7,
                "D_1": 8,
                "C_2": 9,
                "D_2": 10,
                "P11": 11,
                "P22": 12,
                "P33": 13,
                "P12": 14,
                "P13": 15,
                "P23": 16,
                "P44": 17,
                "P55": 18,
                "P66": 19,
            }
            self.statev_label = {
                "T": 0,
                "P": 1,
                "EP": slice(2, 8),
                "a1": slice(8, 14),
                "a2": slice(14, 20),
                "X1": slice(20, 26),
                "X2": slice(26, 32),
                "Hp": 33,
            }
        elif layout == "EPDFA":
            self.n_statev = 33
            self.props_label = {
                "E": 0,
                "nu": 1,
                "G": 2,
                "alpha": 3,
                "sigmaY": 4,
                "Q": 5,
                "b": 6,
                "F_dfa": 11,
                "G_dfa": 12,
                "H_dfa": 13,
                "L_dfa": 14,
                "M_dfa": 15,
                "N_dfa": 16,
                "K_dfa": 17,
            }
            self.statev_label = {
                "T": 0,
                "P": 1,
                "EP": slice(2, 8),
                "a1": slice(8, 14),
                "a2": slice(14, 20),
                "X1": slice(20, 26),
                "X2": slice(26, 32),
                "Hp": 33,
            }
        elif layout == "EPHIN":
            n_plas = self.props[0, 3]
            # should be the same for all gauss_points. If not, needs several
            # assemblies
            self.n_statev = 7 + n_plas * 7
            self.props_label = {
                "E": 0,
                "nu": 1,
                "alpha": 2,
            }
            # several plastic laws i "sigmaY":4+i*9, "k":4+i*9+1, "m":4+i*9+2,
            # "F_hill":4+i*9+3, "G_hill":4+i*9+4, "H_hill":4+i*9+5,
            # "L_hill":4+i*9+6, "M_hill":4+i*9+7, "N_hill":4+i*9+8
            self.statev_label = {
                "T": 0,
                "EP": slice(1, 7),
            }  # Pi:i*7+7, EPi:slice(i*7+8,i*7+14)
        elif layout == "SMADI" or layout == "SMAUT":
            self.n_statev = 17
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "alphaA": 5,
                "alphaM": 6,
                "Hmin": 7,
                "Hmax": 8,
                "k1": 9,
                "sigmacrit": 10,
                "C_A": 11,
                "C_M": 12,
                "Ms0": 13,
                "Mf0": 14,
                "As0": 15,
                "Af0": 16,
                "n1": 17,
                "n2": 18,
                "n3": 19,
                "n4": 20,
                "sigmacaliber": 21,
                "b_prager": 22,
                "n_prager": 23,
                "c_lambda": 24,
                "p0_lambda": 25,
                "n_lambda": 26,
                "alpha_lambda": 27,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
            }
        elif layout == "SMADC":
            self.n_statev = 17
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "G_A": 5,
                "G_M": 6,
                "alphaA": 7,
                "alphaM": 8,
                "Hmin": 9,
                "Hmax": 10,
                "k1": 11,
                "sigmacrit": 12,
                "C_A": 13,
                "C_M": 14,
                "Ms0": 15,
                "Mf0": 16,
                "As0": 17,
                "Af0": 18,
                "n1": 19,
                "n2": 20,
                "n3": 21,
                "n4": 22,
                "sigmacaliber": 23,
                "b_prager": 24,
                "n_prager": 25,
                "c_lambda": 26,
                "p0_lambda": 27,
                "n_lambda": 28,
                "alpha_lambda": 29,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
            }
        elif layout == "SMAAI" or layout == "SMANI":
            self.n_statev = 17
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "alphaA": 5,
                "alphaM": 6,
                "Hmin": 7,
                "Hmax": 8,
                "k1": 9,
                "sigmacrit": 10,
                "C_A": 11,
                "C_M": 12,
                "Ms0": 13,
                "Mf0": 14,
                "As0": 15,
                "Af0": 16,
                "n1": 17,
                "n2": 18,
                "n3": 19,
                "n4": 20,
                "sigmacaliber": 21,
                "b_prager": 22,
                "n_prager": 23,
                "c_lambda": 24,
                "p0_lambda": 25,
                "n_lambda": 26,
                "alpha_lambda": 27,
                "F_dfa": 28,
                "G_dfa": 29,
                "H_dfa": 30,
                "L_dfa": 31,
                "M_dfa": 32,
                "N_dfa": 33,
                "K_dfa": 34,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
            }
        elif layout == "SMAAC":
            self.n_statev = 17
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "G_A": 5,
                "G_M": 6,
                "alphaA": 7,
                "alphaM": 8,
                "Hmin": 9,
                "Hmax": 10,
                "k1": 11,
                "sigmacrit": 12,
                "C_A": 13,
                "C_M": 14,
                "Ms0": 15,
                "Mf0": 16,
                "As0": 17,
                "Af0": 18,
                "n1": 19,
                "n2": 20,
                "n3": 21,
                "n4": 22,
                "sigmacaliber": 23,
                "b_prager": 24,
                "n_prager": 25,
                "c_lambda": 26,
                "p0_lambda": 27,
                "n_lambda": 28,
                "alpha_lambda": 29,
                "F_dfa": 30,
                "G_dfa": 31,
                "H_dfa": 32,
                "L_dfa": 33,
                "M_dfa": 34,
                "N_dfa": 35,
                "K_dfa": 36,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
            }
        elif layout == "SMRDI":
            # unified_TR (transformation + reorientation), isotropic elasticity
            self.n_statev = 30
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "alphaA": 5,
                "alphaM": 6,
                "Hmin": 7,
                "Hmax": 8,
                "k1": 9,
                "sigmacrit": 10,
                "C_A": 11,
                "C_M": 12,
                "Ms0": 13,
                "Mf0": 14,
                "As0": 15,
                "Af0": 16,
                "n1": 17,
                "n2": 18,
                "n3": 19,
                "n4": 20,
                "sigmacaliber": 21,
                "b_prager": 22,
                "n_prager": 23,
                "c_lambda": 24,
                "p0_lambda": 25,
                "n_lambda": 26,
                "alpha_lambda": 27,
                "YReo": 28,
                "HReo": 29,
                "ETRmax": 30,
                "c_lambdaReo": 31,
                "p0_lambdaReo": 32,
                "n_lambdaReo": 33,
                "alpha_lambdaReo": 34,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
                "pTR": 17,
                "areo": slice(18, 24),
                "EReo": slice(24, 30),
            }
        elif layout == "SMRDC":
            # unified_TR (transformation + reorientation), cubic elasticity
            self.n_statev = 30
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "G_A": 5,
                "G_M": 6,
                "alphaA": 7,
                "alphaM": 8,
                "Hmin": 9,
                "Hmax": 10,
                "k1": 11,
                "sigmacrit": 12,
                "C_A": 13,
                "C_M": 14,
                "Ms0": 15,
                "Mf0": 16,
                "As0": 17,
                "Af0": 18,
                "n1": 19,
                "n2": 20,
                "n3": 21,
                "n4": 22,
                "sigmacaliber": 23,
                "b_prager": 24,
                "n_prager": 25,
                "c_lambda": 26,
                "p0_lambda": 27,
                "n_lambda": 28,
                "alpha_lambda": 29,
                "YReo": 30,
                "HReo": 31,
                "ETRmax": 32,
                "c_lambdaReo": 33,
                "p0_lambdaReo": 34,
                "n_lambdaReo": 35,
                "alpha_lambdaReo": 36,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
                "pTR": 17,
                "areo": slice(18, 24),
                "EReo": slice(24, 30),
            }
        elif layout == "SMRAI":
            # unified_TR (transformation + reorientation), isotropic elasticity + DFA anisotropic criterion
            self.n_statev = 30
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "alphaA": 5,
                "alphaM": 6,
                "Hmin": 7,
                "Hmax": 8,
                "k1": 9,
                "sigmacrit": 10,
                "C_A": 11,
                "C_M": 12,
                "Ms0": 13,
                "Mf0": 14,
                "As0": 15,
                "Af0": 16,
                "n1": 17,
                "n2": 18,
                "n3": 19,
                "n4": 20,
                "sigmacaliber": 21,
                "b_prager": 22,
                "n_prager": 23,
                "c_lambda": 24,
                "p0_lambda": 25,
                "n_lambda": 26,
                "alpha_lambda": 27,
                "F_dfa": 28,
                "G_dfa": 29,
                "H_dfa": 30,
                "L_dfa": 31,
                "M_dfa": 32,
                "N_dfa": 33,
                "K_dfa": 34,
                "YReo": 35,
                "HReo": 36,
                "ETRmax": 37,
                "c_lambdaReo": 38,
                "p0_lambdaReo": 39,
                "n_lambdaReo": 40,
                "alpha_lambdaReo": 41,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
                "pTR": 17,
                "areo": slice(18, 24),
                "EReo": slice(24, 30),
            }
        elif layout == "SMRAC":
            # unified_TR (transformation + reorientation), cubic elasticity + DFA anisotropic criterion
            self.n_statev = 30
            self.props_label = {
                "flagT": 0,
                "E_A": 1,
                "E_M": 2,
                "nu_A": 3,
                "nu_M": 4,
                "G_A": 5,
                "G_M": 6,
                "alphaA": 7,
                "alphaM": 8,
                "Hmin": 9,
                "Hmax": 10,
                "k1": 11,
                "sigmacrit": 12,
                "C_A": 13,
                "C_M": 14,
                "Ms0": 15,
                "Mf0": 16,
                "As0": 17,
                "Af0": 18,
                "n1": 19,
                "n2": 20,
                "n3": 21,
                "n4": 22,
                "sigmacaliber": 23,
                "b_prager": 24,
                "n_prager": 25,
                "c_lambda": 26,
                "p0_lambda": 27,
                "n_lambda": 28,
                "alpha_lambda": 29,
                "F_dfa": 30,
                "G_dfa": 31,
                "H_dfa": 32,
                "L_dfa": 33,
                "M_dfa": 34,
                "N_dfa": 35,
                "K_dfa": 36,
                "YReo": 37,
                "HReo": 38,
                "ETRmax": 39,
                "c_lambdaReo": 40,
                "p0_lambdaReo": 41,
                "n_lambdaReo": 42,
                "alpha_lambdaReo": 43,
            }
            self.statev_label = {
                "T_init": 0,
                "xi": 1,
                "ET": slice(2, 8),
                "xi_F": 8,
                "xi_R": 9,
                "rhoDs0": 10,
                "rhoDE0": 11,
                "D": 12,
                "a1": 13,
                "a2": 14,
                "a3": 15,
                "Y0t": 16,
                "pTR": 17,
                "areo": slice(18, 24),
                "EReo": slice(24, 30),
            }
        elif layout == "LLDM0":
            self.n_statev = 10
            self.props_label = {
                "axis": 0,
                "EL": 1,
                "ET": 2,
                "nuTL": 3,
                "nuTT": 4,
                "GLT": 5,
                "alphaL": 6,
                "alphaT": 7,
            }
            self.statev_label = {
                "T": 0,
                "d_22": 1,
                "d_12": 2,
                "p_ts": 3,
                "EP": slice(4, 10),
            }
        elif layout == "ZENER":
            self.n_statev = 8
            self.props_label = {
                "E0": 0,
                "nu0": 1,
                "alpha": 2,
                "E1": 3,
                "nu1": 4,
                "etaB1": 5,
                "etaS1": 6,
            }
            self.statev_label = {"T": 0, "v": 1, "EV": slice(2, 8)}
        elif layout == "ZENNK":
            n_kelvin = self.props[0, 3]
            # should be the same for all gauss_points. If not, needs several
            # assemblies
            self.n_statev = 7 + 7 * n_kelvin
            self.props_label = {
                "E0": 0,
                "nu0": 1,
                "alpha": 2,
            }  # Ei":4+i*4,"nui":5+i*4,"etaBi":6+i*4,"etaSi":7+i*4
            self.statev_label = {
                "T": 0,
                "EV": slice(1, 7),
            }  # vi: i*7+7, EVi: slice(i*7+8,i*7+14)
        elif layout == "PRONK":
            n_prony = self.props[0, 3]
            # should be the same for all gauss_points. If not, needs several
            # assemblies
            self.n_statev = 7 + 7 * n_prony
            self.props_label = {
                "E0": 0,
                "nu0": 1,
                "alpha": 2,
            }  # Ei":4+i*4,"nui":5+i*4,"etaBi":6+i*4,"etaSi":7+i*4
            self.statev_label = {
                "T": 0,
                "EV_tilde": slice(1, 7),
            }  # vi: i*7+7, EVi: slice(i*7+8,i*7+14)
        elif layout == "SMAMO":
            nvariants = self.props[0, 7]
            # should be the same for all gauss_points. If not, needs several
            # assemblies
            self.n_statev = nvariants + 8
            self.props_label = {}
            self.statev_label = {}
        elif layout == "SMAMC":
            nvariants = self.props[0, 8]
            # should be the same for all gauss_points. If not, needs several
            # assemblies
            self.n_statev = nvariants + 8
            self.props_label = {}
            self.statev_label = {}
        elif layout == "NEOHC":
            self.n_statev = 1
            self.props_label = {
                "mu": 0,
                "kappa": 1,
            }
            self.statev_label = {"T": 0}
            self._Lt_from_F = True
        elif layout == "MOORI":
            self.n_statev = 1
            self.props_label = {
                "C_10": 0,
                "C_01": 1,
                "kappa": 2,
            }
            self.statev_label = {"T": 0}
            self._Lt_from_F = True
        elif layout == "YEOHH":
            self.n_statev = 1
            self.props_label = {
                "C_10": 0,
                "C_20": 1,
                "C_30": 2,
                "kappa": 3,
            }
            self.statev_label = {"T": 0}
            self._Lt_from_F = True
        elif layout == "ISHAH":
            self.n_statev = 1
            self.props_label = {
                "C_10": 0,
                "C_20": 1,
                "C_01": 2,
                "kappa": 3,
            }
            self.statev_label = {"T": 0}
            self._Lt_from_F = True
        elif layout == "GETHH":
            self.n_statev = 1
            self.props_label = {
                "C_1": 0,
                "C_2": 1,
                "kappa": 2,
            }
            self.statev_label = {"T": 0}
            self._Lt_from_F = True
        elif layout == "SWANH":
            self.n_statev = 1
            self.props_label = {
                "N_Swanson": 0,
                "kappa": 1,
                # Nb of Swanson parameters : 2+i*4, i being the number of
                # Swanson modes
                # (A, B, alpha, beta) are vectors of size N_Swanson
            }
            self.statev_label = {"T": 0}
            self._Lt_from_F = True
        else:
            raise ValueError(
                "Invalid umat_name: expected a 5-letter simcoon name, optionally with the _closed suffix."
            )

    def _umat_options(self, assembly, *, in_material_frame, ndi):
        wf = getattr(assembly, "weakform", None)
        # Direct tangent output needs neither frame rotation nor plane-stress
        # condensation. Otherwise Fedoo converts the box tangent.
        convert = bool(
            self.supports_tangent_output
            and assembly._nlgeom
            and not in_material_frame
            and ndi == 3
            and getattr(wf, "convert_tangent", False)
        )
        return {
            # F and stress use different bases in the rotating material frame.
            "work_correction": not in_material_frame,
            "tangent_output": wf._tangent_output if convert else "box",
        }, convert

    def _call_umat(
        self, *args, corate, work_correction=True, tangent_output="box", **kwargs
    ):
        """Dispatch the generic MechanicalUMAT call to Simcoon.

        ``corate`` is None under the total formulation (``nlgeom="TL"``), which has no rate.

        A step-cut request from the law is routed to the solver's failed-increment path
        (InvalidKinematicStateError), which retries the increment with a smaller time step.
        """
        if corate is None:
            kinematic_form = {"kinematic_form": "total"}
        else:
            kinematic_form = {"corate": _CORATE_CODES[corate]}
        try:
            evaluate = sim.umat if self.umat is None else self.umat
            return evaluate(
                self.umat_name,
                *args,
                **kinematic_form,
                work_correction=work_correction,
                tangent_output=tangent_output,
                ncp=self.ncp,
                **({} if self.integrator is None else {"integrator": self.integrator}),
                **kwargs,
            )
        except sim.StepCut as exc:
            raise InvalidKinematicStateError(str(exc)) from exc
