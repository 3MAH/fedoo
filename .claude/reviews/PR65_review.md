# Revue de la PR #65 — tangentes cohérentes poutre/coque et post-traitement en section

- **PR** : « Add consistent beam tangents and beam/shell section post-processing », `improve_beam_shell` → `master`
- **Date** : revue du 2026-10-12, mise à jour le 2026-10-13 après correctifs
- **État revu** : tête de PR `5357828`, lue via `gh` (lecture seule) alors que le checkout local était à `ededd25`.
- **État actuel** : la branche est à `b626f7c`, à jour avec `origin/improve_beam_shell`. Ce commit contient les correctifs des points 1.1, 1.2 et 1.4 (voir « Suivi »).
- **Périmètre** : surtout les commits depuis `ec11547` (tangente coque, cache des tangentes, init différée du drill, corrections de cinématique et de sorties). Le premier commit `ce8f41f` n'a eu qu'une passe légère.
- **Passes** : `/code-review`, agent `fedoo-code-specialist`, agent `fedoo-theory-specialist`.

## Verdict

La tangente cohérente est saine : elle est la dérivée exacte du résidu implémenté, et les caches n'ont pas d'état périmé. Au moment de la revue, la PR n'était pas fusionnable : défaut d'objectivité côté coque, export cassé et changements de comportement silencieux sur les sorties.

Depuis `b626f7c`, les trois défauts bloquants (1.1, 1.2, 1.4) ont un correctif en place, **non encore validé par les tests**. Le point 1.3 est requalifié en compromis assumé. Restent ouverts les changements silencieux du §2, le recouvrement du §3 et les tests manquants du §8.

## Suivi (2026-10-13)

| Point | Statut | Détail |
|---|---|---|
| 1.1 Repère coque | Corrigé dans `b626f7c`, non testé | `plate.py:184` (`R Q^T`), `_shell_tangent.py:159` (signe de `dguide`), test `test_rigid_rotation_has_zero_internal_force` |
| 1.2 Export pyvista/VTK | Corrigé dans `b626f7c`, non testé | `dataset.py:2310` saute les champs `_…`, test `test_nonlinear_shell_exports_to_pyvista` |
| 1.3 `assume_sym=True` poutre | **Pas un défaut** : décision de l'auteur | Réglage explicite honoré sans erreur ni avertissement |
| 1.4 Défaut de sortie coque | Corrigé dans `b626f7c`, non testé | `shell_recovery.py:52` (face supérieure), `beam_recovery.py` (égalités d'`abs_max`), 3 tests adaptés |

- **Aucun test n'a tourné** sur ces correctifs : seuls `ruff format` et `ruff check` passent. À lancer : `tests/test_shell_corotational_tangent.py`, `tests/test_shell_output_points.py`, `tests/test_beam_output_points.py`, `tests/test_saved_beam_recovery.py`.
- **Message de commit** : `b626f7c` s'intitule « Add support for log_u strain-space corate » mais contient uniquement ces correctifs (11 fichiers, aucun lié à log_u). Les trois correctifs y sont en un seul bloc, et ce commit est conservé tel quel (décision de l'auteur). Les patchs séparés dans `.claude/reviews/pr65-commits/` ne servent plus qu'à lire chaque correctif isolément.
- **Non relu avec le nouveau défaut coque** : le dialogue « Shell… » du viewer.
- **À confirmer par le test 1.2** : que `"Stress"`, lui aussi 3-D, se convertit bien aux nœuds dans `to_pyvista`.

## Niveau de preuve

| Marque | Signification |
|---|---|
| **Exécuté** | reproduit numériquement |
| **Dérivé** | établi par dérivation ou en suivant le chemin de code de bout en bout |
| **Plausible** | inféré à la lecture, non confirmé |

Seuls deux points ont été exécutés : le repère coque (réplique numpy autonome de `_compute_local_dof`, sans import de fedoo) et l'export pyvista (checkout local). Aucun test fedoo ni aucune simulation n'a tourné : le statut des tests FD et les taux de convergence sont repris des tests de la PR.

Les numéros de ligne sont ceux de l'arbre local `ededd25`, sauf mention « (tête) », où ils sont estimés à partir des hunks du diff.

---

## 1. Défauts bloquants relevés à la revue

Les constats ci-dessous décrivent l'état à `5357828`. Leur statut actuel est dans le tableau « Suivi ».

### 1.1 Repère coque non objectif quand `true_drilling_rotation=False` — Exécuté — corrigé dans `b626f7c`

- **Où** : `fedoo/weakform/plate.py:183-185`, `fedoo/weakform/_shell_tangent.py:158-159`.
- **Défaut** : le repère d'essai est mis à jour par `R_trial = R Q` (soit `e1 <- Q^T e1`) au lieu de `R_trial = R Q^T`. `5357828` a corrigé exactement cette expression pour la poutre (`beam.py:271-274`, `_beam_tangent.py:180`) mais pas pour la coque. Le défaut existe déjà sur master.
- **Mesure** (un quad plan, rotation rigide de 0,3 rad en 3 pas) :

  | Axe de rotation | `\|psi_loc\|` tel que codé | `max\|u_loc\|` tel que codé | Avec `R Q^T` |
  |---|---|---|---|
  | normale | 0,60 (= 2α) | 0,445 | 1e-16 |
  | oblique | 0,39 | 0,28 | 1e-16 |
  | dans le plan | 1e-16 | 1e-16 | 1e-16 |

- **Conséquence** : déformation de membrane parasite d'environ `-2α²` et réaction de drilling sous toute rotation rigide dans le plan, donc un équilibre faux dans ce mode.
- **Avec `true_drilling_rotation=True`** : l'ajustement de Procrustes efface l'erreur (1e-16 dans les deux cas).
- **Piège** : la tangente dérive la même convention (`dguide = guide^T [theta]`), donc le test FD passe. Les deux lignes sont à inverser ensemble.
- **Recoupement** : trouvé indépendamment par l'agent théorie (numériquement) et l'agent code (par l'algèbre).
- **Correctif** : `R_trial = R Q^T` et `dguide = θ × guide`, inversés ensemble. Le test ajouté applique une rotation rigide en 3 pas (axe normal et axe oblique, deux modes de drilling) et vérifie un effort interne nul. Les résultats changent seulement pour `true_drilling_rotation=False`.

### 1.2 Export pyvista/VTK cassé pour les coques non linéaires et stratifiées — Exécuté — corrigé dans `b626f7c`

- **Où** : `fedoo/core/output.py:892` (tête).
- **Défaut** : ces coques stockent désormais un champ privé `_ShellStress` 3-D `(6, n_épaisseur, n_gp)` dans `gausspoint_data`. `DataSet.to_pyvista()`, inchangé, convertit chaque champ aux nœuds et échoue sur un tableau 3-D.
- **Scénario** : demander `"Stress"` ou `"ShellStress"` sur un assemblage `ShellHomogeneousNonLinear` / `ShellLaminate`, puis `res.to_pyvista()` ou `res.to_vtk()` → `ValueError: could not interpret dimensions`.
- **Régression** : ces exports fonctionnaient avant la PR.
- **Correctif** : `to_pyvista` ignore les champs de Gauss dont le nom commence par `_`, convention déjà utilisée dans `output.py`. Cela couvre aussi les `_Section_*`.

### 1.3 `assume_sym=True` honoré avec la tangente cohérente poutre — Dérivé — compromis assumé, pas de correctif

> **Décision de l'auteur (2026-10-13)** : un `assume_sym` posé explicitement est un choix délibéré. La matrice symétrisée est une tangente approchée ; Newton converge quand même dans la grande majorité des cas, avec un assemblage et une résolution nettement moins chers. Ni erreur ni avertissement. Le constat ci-dessous reste exact sur le plan théorique (la tangente n'est alors pas la dérivée du résidu), mais ce n'est pas un défaut à corriger.

- **Où** : `BeamEquilibrium.initialize` (tête), `fedoo/core/assembly.py:426-431`.
- **Constat** : `assume_sym` n'est résolu que s'il vaut `None`. Un `assembly.assume_sym = True` explicite est conservé, l'assemblage saute les blocs inférieurs et miroite les blocs supérieurs d'une matrice non symétrique : la tangente est approchée, sans message.
- **Test associé** : `test_symmetry_default_and_explicit_settings` valide le cas `(True, True, None, "assembly", True)` ; c'est donc le comportement voulu.
- **Conséquence attendue** : convergence au mieux linéaire, et échec possible dans les cas fortement non symétriques (états 3D avec grandes rotations locales).
- **Incohérence** : la coque fait l'inverse et force `False` (`_shell_tangent.py:72`).
- **Non protégé non plus** : `pb.set_solver(symmetric=True)`, CG et `LinearBuckling` sur cette tangente.

### 1.4 Défaut de sortie coque : face supérieure → enveloppe au signe instable — Dérivé (instabilité du signe : plausible) — corrigé dans `b626f7c`

- **Où** : `fedoo/core/problem.py:181` (`position` par défaut 1 → `None`), `fedoo/util/beam_recovery.py:34` et `:167` (`reduction="abs_max"`, `argmax(|valeur|)`).
- **Défaut** : `pb.get_results(assemb, "Stress")["Stress", "XX"]` renvoyait la face supérieure ; il renvoie maintenant la valeur de plus grand module parmi bas/milieu/haut.
- **Scénario** : plaque homogène en flexion quasi pure, `σ_haut = −σ_bas`. Sur une égalité exacte le premier indice gagne (face inférieure) ; sinon l'arrondi décide point de Gauss par point de Gauss. Les scripts existants obtiennent un signe opposé ou un champ moucheté, sans erreur.
- **Indice** : la tête renomme `test_shell_none_still_selects_top_face` en `..._selects_largest_face_stress` et inverse son assertion.
- **Effets associés** :
  - `gausspoint_data["Stress"]` lu directement passe de `(6, n_gp)` à `(6, n_points, n_gp)`.
  - L'enveloppe composante par composante n'est pas un tenseur et n'est pas invariante par changement de repère (la rotation est appliquée avant la réduction).
  - `CHANGELOG.md:57-66` range ce changement sous « Added » et non « Changed ».
- **Correctif** :
  - `ShellOptions` revient à la face supérieure par défaut (`reduction=None`, `position=1.0`) ; `abs_max` reste disponible via `shell_options`.
  - `abs_max` traite comme égales les amplitudes à 1e-9 près (relatif) et retient alors le **premier** point de la section. Le signe d'une distribution symétrique ne dépend plus de l'arrondi, et les attentes des tests existants sur les égalités exactes sont conservées. Pour une coque, le premier point est la face inférieure.
  - Le stockage reste `(6, n_points, n_gp)` quand `position=None` ; c'est maintenant noté en « Changed » dans le CHANGELOG.
  - Tests adaptés : `test_signed_extrema_and_atomic_selection`, `test_shell_default_read_selects_top_face_stress` (renommé), et le test du viewer, qui fixe `reduction="abs_max"` explicitement (`test_viewer_lists_shell_components_with_thickness_reduction`).

---

## 2. Changements de comportement silencieux

À assumer (CHANGELOG, section « Changed ») ou à annuler.

| # | Changement | Où | Scénario | Preuve |
|---|---|---|---|---|
| 2.1 | Pénalité de drilling figée sur le `H[2][2]` initial, y compris sur le chemin par défaut | `plate.py`, `get_weak_equation` (tête), `_drill_reference` | Section `ShellHomogeneousNonLinear` élasto-plastique avec `consistent_tangent=False` : la réaction de drilling passe de `c·H22(tangent)` à `c·H22(initial)`. Les résultats des runs existants bougent (la recette gyroïde Johnson-Cook est dans cette classe). Aucune entrée CHANGELOG. | Dérivé |
| 2.2 | `AssemblySum` : champ absent → `NameError` | `output.py:440` (tête) | Liste de sorties partagée contenant un champ qu'aucun sous-assemblage ne fournit (`Statev`, `Wm`, `PK2`…) : omis sur master, erreur au premier `save_results` sauf `ignore_missing=True`. | Dérivé |
| 2.3 | Mélange poutre+coque avec `position=1` → `ValueError` | `output.py` (tête) | Valide sur master (coques seules), lève maintenant `Mixed beam/shell output requires position=None`. | Dérivé |
| 2.4 | `except Exception: if ignore_missing: return None` | `output.py` (tête) | Toute erreur de programmation devient « champ manquant ». | Dérivé |
| 2.5 | Sous-classes de `ShellBase` sans `_recovery_model` | `constitutivelaw/shell.py:317` | `get_results(assemb, "Strain")` lève `NotImplementedError`, remonté en `NameError`. Une sous-classe qui pose `_recovery_model='homogeneous_linear'` sans surcharger `get_stress` boucle à l'infini entre `get_stress` et `get_output_tensors`. | Dérivé |
| 2.6 | Défaut poutre `consistent_tangent` : `True` → `False` | `BeamEquilibrium` (tête), `CHANGELOG.md:81` | La description de la PR et le CHANGELOG disent encore « activé par défaut ». | Dérivé |
| 2.7 | `consistent_tangent` coque est un attribut modifiable | `plate.py:101`, `:340` | `wf.consistent_tangent = True` après `initialize` : pas de `_ShellTangentDof`, pas d'élément alias, `assume_sym` non résolu → `KeyError`. La poutre a une propriété en lecture seule. | Dérivé |
| 2.8 | Repère des tenseurs par défaut dans le viewer : local → global | `fedoo/util/viewer.py` (`_viewer_tensor_field`, `beam_csys`) | Les vues existantes changent. Viewer seulement survolé. | Plausible |

---

## 3. Recouvrement en section

| # | Défaut | Où | Conséquence | Preuve |
|---|---|---|---|---|
| 3.1 | Cisaillement transverse coque uniforme `G·gamma` au lieu de `τ(z) = (3Q/2h)(1 − ζ²)` | `util/shell_recovery.py:133`, `constitutivelaw/shell.py:293-303`, `:132` | `∫τ dz = Q/k ≠ Q` si `k ≠ 1`. Avec `k = 5/6` : 1,2 Q/h partout, contre un pic réel de 1,5 Q/h et zéro aux faces. Von Mises en face pollué. Stratifiés : `G_couche·gamma` constant par morceaux, discontinu aux interfaces. | Dérivé |
| 3.2 | Pas d'extrapolation pour les grandeurs linéaires (`extrapolate=False`) | `util/shell_recovery.py:339` (tête) | Coque sauvée avec `output_points=[-0.5, 0.5]`, lue à `position=1.0` avec `source='auto'` : valeur à 0,5, soit la moitié de la contrainte de flexion en face. Le chemin recalculé extrapole correctement. | Dérivé |
| 3.3 | `Stress_vm`, `_pc`, `_pdir` stockés en `(n_points, n_gp)` sans métadonnées de section | `core/output.py:693` (tête) | Lu par `get_data`, le viewer et `to_pyvista` comme un champ vectoriel à 32 composantes ; aucune réduction ni sélection de point. | Dérivé |
| 3.4 | Tuple de deux points lu comme `(y, z)` | `constitutivelaw/beam.py:387` | `position=((-1, 0), (1, 0))` évalue les points (−1, 1) et (0, 0) ; la même donnée en liste évalue (−1, 0) et (1, 0), avec une forme de sortie différente. | Dérivé |
| 3.5 | `from_section_description` reconstruit depuis `section_registry[kind]` en ignorant `cls` | `constitutivelaw/beam.py:88` | Une sous-classe de `BeamCircular` qui surcharge `shear_stress` ou `torsion_stress` est remplacée par la classe de base ; ses attributs propres donnent `AttributeError`, rapporté comme « champ non disponible ». | Dérivé |
| 3.6 | Signe d'`abs_max` indéfini sur égalité | `util/beam_recovery.py:167-168` | Voir 1.4. Corrigé dans `b626f7c` : égalité à 1e-9 près → premier point. | Dérivé |
| 3.7 | Tube et sections génériques : cisaillement moyen `Q/A` | `constitutivelaw/beam.py:376-378` | Théorie de l'anneau mince : `τ_max = 2Q/A`. Non conservatif jusqu'à 2×. Documenté dans le code. | Dérivé |
| 3.8 | Disque : moyenne sur la corde (4/3), une seule composante | `constitutivelaw/beam.py:455-460` | La résultante est exacte. Valeur exacte au centre `(3 + 2ν)/(2(1 + ν))·Q/A` : 1,50 à ν = 0, 1,385 à ν = 0,3. `τ_xz` manquant viole la condition de bord libre hors des axes. Formule citée de mémoire (Timoshenko & Goodier §122), seules les valeurs à ν = 0,3 ont été recoupées. | Plausible |

---

## 4. Théorie de la tangente

### Formulation

Les deux éléments utilisent une forme corotationnelle indépendante de l'élément sur le maillage courant (UL uniquement). Les triades nodales sont mises à jour par un spin spatial à gauche, `N <- exp(dθ) N`. Résidu implémenté :

```
r(v) = ∫_Ω_cur (B(x_cur) T v)^T s dΩ,   s = D B(x_cur) q,   T = blockdiag(R)
```

Trois propriétés de ce résidu :

- **Pas de `T_s^{-T}` sur les moments** : `m_glob = R^T m_loc`, là où la forme conjuguée en énergie est `R^T J_l^{-T}(psi) m_loc`.
- **Pas de projecteur** : inutile pour une poutre droite ou une facette plane, car `B` annule les modes rigides de l'élément courant.
- **`B` et la mesure utilisent la longueur/l'aire courante** : déformation axiale `(L − L0)/L`, raideur de flexion `EI/L`.

### Termes de la linéarisation

| Terme | Poutre | Coque | Statut |
|---|---|---|---|
| Matériel `eps(v)^T D B du_loc` | `beam.py:482-484` | `plate.py:476-492` | présent |
| Correction de déformation `B(dq − du_loc) + dB q` | `_beam_tangent.py:160-199, 282-284` | `_shell_tangent.py:209-222, 495` | présent, exact |
| Interpolation virtuelle `(dB v)^T s` | `beam.py:549-553` | `interpolation_work` (FI/SRI/MITC) | présent |
| Mesure `eps(v)^T s d(dΩ)/dΩ` | `beam.py:556-562` | `_relative_area_derivative` | présent |
| Rotation du repère `(B dT v)^T s` | `beam.py:565-569` | `_shell_tangent.py:502-511` | présent |
| Dérivée de `T_s^{-T}` / projecteur | — | — | absente par construction (pas dans le résidu) |

**Exactitude.** La tangente est la dérivée exacte du résidu implémenté et elle est écrite pour la même variable que la mise à jour (spin spatial multiplicatif). L'équilibre obtenu est celui du résidu ci-dessus, qui diffère du modèle corotationnel conjugué en énergie de O(|psi_loc|) sur les moments et O(déformation) sur la raideur ; les deux écarts s'annulent avec le raffinement à petites déformations.

### Symétrie

La tangente n'est pas symétrique, y compris à l'équilibre. Trois sources :

- (a) Non-intégrabilité du spin : s'annule à l'équilibre sans moment appliqué.
- (b) `T_s^{-T}` omis : persiste dans les états réellement 3D.
- (c) `B(L)` : `dM/dL = −(EI/L²)(4θ1 + 2θ2)` alors que `dN/dθ = 0`. Même la poutre 2D est faiblement non symétrique, de l'ordre de la rotation locale. Dérivé, non mesuré.

Le code conserve la partie non symétrique. C'est cohérent avec `assume_sym=False`. Un `assume_sym=True` explicite la symétrise volontairement (voir 1.3).

### Autres écarts

- **Quads gauchis** : pas de projecteur ni de correction de gauchissement. Le `B` projeté n'annule plus les rotations rigides autour des axes du plan ; un élément gauchi et chargé viole l'équilibre des moments en O(N × gauchissement). Préexistant. Dérivé, non mesuré.
- **Corrections de `5357828`, indispensables** : à `ededd25` le signe de la flexion dans l'épaisseur est inversé (`eps = eps_0 + zχ` au lieu de `eps_0 − zχ`, faces haut/bas échangées, stratifiés non symétriques fléchissant à l'envers) et le repère poutre 3D a le défaut `R Q` (torsion locale sous rotation rigide axiale).

---

## 5. Caches et init différée du drill

### Caches des tangentes (`a69ec56`) : aucun état périmé trouvé

- **Coque `_ShellTangentOperators`** : retiré dans `update` (`plate.py:332`) et `set_start` (`:387`), reconstruit dans `update_2` ou paresseusement (`:576-578`). `Assembly.set_start` appelle le `set_start` de la weakform avant l'instantané (`assembly.py:827-835`), donc `sv_start` ne le contient jamais et `to_start` reconstruit toujours depuis l'état restauré. Le commentaire `plate.py:561-562` est sans objet.
- **Poutre `_BeamTangentOperators`** : retiré dans `update` seulement (`beam.py:145`). L'instantané `sv_start` contient les opérateurs de l'état convergé et `to_start` restaure les données correspondantes (`beam.py:443-463`). Cohérent.
- **Line search** : `_save_sv` / `_load_sv` (`assembly.py:1762-1772`) restaurent les deux caches. Toute sortie de la boucle NR passe par un `update` complet ou un `to_start`.
- **Entrées remplacées, jamais mutées** : le rollback tient.
- **Signe** : les tests FD comparent `+matrix @ d` à la dérivée de `−global_vector`, conforme à `D = −R`.
- **DOF** : colonne `var*nn + node`, cohérent avec la disposition bloquée de fedoo.

### Jacobien inverse potentiellement périmé — Plausible

- **Où** : `_shell_tangent.py:234` lit `geometry.inv_jacobian_matrix` depuis `mesh._elm_interpolation[ng]`, objet partagé entre le maillage de référence et `assembly.current.mesh` (`assembly.py:1482`, copie superficielle) et réécrit par chaque `_compute_gaussian_quadrature_mat` (`core/mesh.py:1572-1578`).
- **Scénario** : après `Assembly.set_start`, la tangente est reconstruite sans recalcul du jacobien. Si un autre assemblage d'un `AssemblySum` sur le même maillage et le même `n_elm_gp`, ou un post-traitement sur le maillage de référence, a tourné en dernier, l'inverse appartient à une autre géométrie.
- **Effet** : tangente de début d'incrément fausse (résidu intact), donc prédiction dégradée et convergence plus lente. Le chemin `update_2` est sûr.

### Init différée du drill (`ededd25` et tête)

- La « référence de drill » est l'échelle de raideur `G h`, pas une rotation : la différer ne change que le moment où la constante est lue.
- Stockée par assemblage dans `sv["_ShellDrillReference"]` : sûre pour les copies de weakform et les weakforms partagées.
- Un `to_start` au premier incrément la jette ; elle est recalculée depuis l'état matériau restauré, avec la même valeur.
- `assembly.reset()` l'efface avec la loi.
- **Risques restants** : une section dont la raideur change légitimement (dépendance en température ou en temps, édition entre deux résolutions) garde une pénalité figée. `self._mitc` et `_store_local_pos` vivent sur la weakform (préexistant) : une weakform partagée par un assemblage MITC et un non-MITC donne le mauvais `generalized_strain_operator`.

---

## 6. Coût de la tangente coque

Estimations de lecture, rien n'a été mesuré.

- **Termes DiffOp** : jusqu'à nd² termes nodal×nodal (576 pour quad4, nd = 24) plus environ 17 sous-opérateurs virtuels × 24 champs nodaux (≈ 408). Soit environ 1000 produits `BᵀDB` contre environ 50 pour la tangente par défaut. Structurel.
- **Tableaux denses `ne·ng·nd²`** : `interpolation_work`, `frame_rotation` (`_shell_tangent.py:477, 502`), leur somme (`plate.py:616`) et les `values` rassemblées (`:447-451`). Environ 18 ko par quad4 et par tableau, soit ≈ 7 Go en pic pour 100k quad4 et ≈ 3 Go pour 100k tri3. `_BATCH_SIZE = 64` ne borne que les transitoires.
- **Pas de boucle Python par élément** : une boucle par lots de 64 (`_shell_tangent.py:482`) et une boucle 8×8 sur `H` (`plate.py:591-596`).

Gains identifiés :

| Gain | Où | Détail |
|---|---|---|
| DiffOp tangent construit deux fois par itération NR | `non_linear.py:990` puis `:1086` | `update("vector")` le construit et le jette, `update("matrix")` le reconstruit. Le mettre en cache à côté des opérateurs. |
| Une préparation de trop par incrément | `update_2` puis `set_start` | k+2 préparations là où k+1 suffisent. |
| Opérateurs des alias nodaux reconstruits à chaque changement de géométrie | `_shell_tangent.py:55-63`, `assembly.py:998-1034` | Les opérateurs de valeur ne dépendent pas de la géométrie et leurs dérivées ne servent jamais. Une classe sans `shape_function_derivative_gp` les sauterait via la garde `assembly.py:1026`. |
| Indexation creuse par dérivée et par lot côté poutre | `_beam_tangent.py:60` | Le chemin rapide `data.reshape` de la coque (`_shell_tangent.py:288-289`) conviendrait. |
| `get_data` reconstruit des `DataSet` par sous-maillage | `core/dataset.py:1456` (tête) | Au moins 2·S `DataSet` temporaires par lecture sur un MultiMesh à S sous-maillages, O(S²) pour une lecture en section. Mettre en cache la carte des champs dérivés par trame. |
| `integration_stresses` calculé deux fois par sauvegarde | `core/output.py:887` (tête) | Stratifiés : recouvrement doublé et tableau `(6, n_épaisseur, n_gp)` + repères écrits à chaque trame, même pour une position explicite. |

Non tracé : `ExplicitDynamic` avec `consistent_tangent=True` préparerait une tangente jamais utilisée à chaque pas.

---

## 7. Réutilisation et duplication

| Code nouveau | Déjà dans l'arbre | Verdict |
|---|---|---|
| `_skew`, `_log_derivative` (`_beam_tangent.py:16, 25`), importés par `_shell_tangent.py:14` | Algèbre de rotation dans `constraint/rigid_tie.py:196, 224` et `rigid_body.py`, non partagée | Pas un doublon d'un helper public, mais des helpers SO(3) dans un module privé poutre : leur donner un emplacement neutre |
| `_to_global` (`util/beam_tensors.py:7-41`) | `Mechanical3D.local2global_stress/strain` (`core/mechanical3d.py:294-306`), `to_voigt` (`util/recovery.py:179`) | Doublon |
| Repère et ajustement dans le plan de `_kinematics` (`_shell_tangent.py:149-208`, forme atan2) | Le même repère dans `_compute_local_dof` (`plate.py:187-234`, forme SVD) | Deux implémentations d'une même cinématique, reliées seulement par le test FD |
| `_projected_inverse_derivatives`, `_relative_area_derivative` (`_shell_tangent.py:226-258`) | `compute_jacobian_with_inverse` (`lib_elements/element_base.py:179`) | Re-dérivé |
| `phi` et formules dB/dL (`_beam_tangent.py:87-127`) | `Beam_rotZ._compute_phi` (`lib_elements/beam.py:299-313`) | Formule dupliquée, à synchroniser à la main |
| Alias nodaux et variante `<elm>_consistent` (`_shell_tangent.py:20-74`) | `CombinedElement` + `set_variable_interpolation` + `variable_alias` | Bonne réutilisation |
| Dérivée MITC via `compute_parametric_b` (`_shell_tangent.py:397-403`) | `_BaseMITC` (`lib_elements/plate.py:55-85`) | Bonne réutilisation |
| `util/beam_recovery.py`, `util/shell_recovery.py` | `util/recovery.py` (gradient/hessien) | Pas de recouvrement. Deux `validate_positions` de sémantique différente (`beam_recovery.py:11`, `shell_recovery.py:10`), et `use_stored_beam_field` réutilisé pour les coques (règle des noms neutres) |

---

## 8. Tests

### Couverts

- FD coque de la tangente assemblée contre le résidu, sur un état tourné et déformé (rotations ≈ 0,2 rad, gradients de 8 %) : jacobien complet pour `pquad4mitc`, trois directions aléatoires pour `ptri3mitc`, `pquad4`, `pquad4sri`, `pquad8mitc` et drilling désactivé.
- FD poutre : jacobien complet en 2D et 3D, avec et sans cisaillement, avec nœuds partagés.
- Rollback, une préparation par update, test fumée Newmark, et (tête) objectivité poutre et défauts de symétrie.

### Manquants

- ~~**Objectivité coque sous rotation rigide**~~ : ajouté dans `b626f7c` (`test_rigid_rotation_has_zero_internal_force`), à faire tourner.
- **Espace nul des rotations** : `K psi_rot = w × f` par élément, nul sur un assemblage libre auto-équilibré.
- **`‖K − K^T‖/‖K‖`** sur un état convergé plan et un état 3D, pour documenter l'asymétrie.
- **FD après un incrément validé** (`pb._U ≠ 0`, `sv_start` peuplé) : tous les états FD sont atteints en un pas.
- **Section réellement plastifiée** : le cas « EPICP » a une limite d'élasticité de 1e6 et ne plastifie jamais.
- **Éléments coques partageant des nœuds** : le maillage FD à deux éléments est disjoint.
- **Éléments non couverts** : `ptri6mitc`, `pquad9(mitc)`, `ptri3`, `ptri3sri`, `pquad8`.
- **Valeurs analytiques** (les tests de grande déflexion ne vérifient que le résidu final) :
  - enroulement sous `M = 2πEI/L` (cercle fermé) ;
  - elastica avec `PL²/EI = 1` (Mattiasson 1981 : `w/L = 0,302`, `u/L = 0,056`) ;
  - coude à 45° de Bathe-Bolourchi (3D) ;
  - un cas coque de Sze-Liu-Lo 2004.
- **Nombre d'itérations de Newton**, au plus 5.
- **Recouvrement** : `∫τ dz = Q` pour une coque avec `k ≠ 1`, `τ_max` du tube. L'égalité d'`abs_max` est couverte depuis `b626f7c` sur des valeurs imposées, pas sur une vraie flexion pure.
- **Line search ou IPC avec la tangente cohérente**, `AssemblySum` sur maillage partagé (§5), surcharge d'`assume_sym` coque, `NotImplementedError` en `nlgeom="TL"`.
- **Viewer** : diff d'environ 500 lignes sans aucun test depuis le retrait des tests Qt (`fcba237`).

---

## 9. Compatibilité FDH5 et dataset

- Les fichiers FDH5 sans métadonnées se lisent comme `{}` ; l'ancienne forme chaîne JSON reste acceptée.
- NPZ/FDZ (tête) : la clé `_fedoo_metadata` est ignorée par les filtres de suffixe des anciens `load_dict`, donc lisible dans les deux sens. `json.dumps(default=lambda v: v.tolist())` lève `AttributeError` sur tout objet non tableau.
- Les propriétés de section sont écrites comme datasets `_Section_*` dans les groupes de données : les anciens lecteurs les verront comme des champs ordinaires.
- Positions scalaires poutre rejetées : master n'avait pas de `Stress` poutre, ce n'est pas une régression en soi. La régression est le cas mixte 2.3.

---

## 10. Ce qui est correct

- La tangente est la dérivée exacte du résidu implémenté, poutre et coque.
- `_log_derivative` est le jacobien gauche inverse de SO(3) : erreur FD 9e-11 à `|psi| = 1,2`, série aux petits angles correcte.
- Dérivées cinématiques poutre 2D et 3D, formules `B_L` (`phi = 24 I (1 + ν)/(k A L²)`), alias Lin2 `_BeamMean`.
- Section rectangulaire :
  - `Iyy = a b³/12`, `Izz = b a³/12`, avec `a` selon y et `eps = eps_0 + z κ_y − y κ_z` (master les avait échangés) ;
  - cisaillement parabolique avec le facteur 3/2 ;
  - série de Saint-Venant re-dérivée depuis la fonction de Prandtl, dans les deux orientations : `J/a⁴ = 0,1406`, `T/(τ_max a b²) = 0,2082 / 0,2459 / 0,3123` pour `a/b = 1 / 2 / 10`, maximum au milieu du grand côté.
- Inertie de rotation `ρ (Iyy + Izz)` (tête).
- Facteurs de correction de cisaillement : 5/6, 0,9, 0,5.
- Coque : coordonnée d'épaisseur `z = ζ h/2`, choix du côté d'interface, extrapolation linéaire exacte pour les sections élastiques.
- Drilling : la forme de référence `_InitialNodeLocalPos` est prise en configuration non déformée ; `c` s'annule sous mouvement rigide quand le repère est correct.
- MITC et SRI évalués sur la géométrie projetée courante.

---

## 11. Non vérifié

- Aucun test fedoo ni simulation : statut FD et taux de convergence repris des tests de la PR.
- L'asymétrie 2D (source c) est dérivée seulement.
- La dérivée MITC `compute_parametric_b` et la réplication des normales tri6/quad8 sont lues, non vérifiées.
- Un éventuel hourglass de drilling avec intégration à un point sur `pquad4sri` : plausible, non vérifié.
- Tangente cohérente avec `LinearBuckling` / `Modal`, ou avec `GeneralizedAlpha` à `alpha_f ≠ 0` et amortissement de Rayleigh (`time/generalized_alpha.py:457-495`).
- Les valeurs Dirichlet en rotation sont imposées additivement (`_Xbc`), exact seulement pour une rotation d'axe fixe ; préexistant, non analysé.
- `_write_metadata_tree` avec des valeurs `None` ou des listes de chaînes.
- Si des champs nodaux ou globaux (`Disp`, `Fext`) peuvent atteindre le nouveau `NameError` (2.2).
- La logique du viewer, les versions de tête d'`output.py` et `shell.py` au-delà des hunks, et les 31 fichiers du premier commit `ce8f41f` hors `fdh5.py` et `output.py`.

---

## 12. Décisions ouvertes

| Décision | Recommandation |
|---|---|
| Défaut de sortie coque (1.4) | **Tranché** : face supérieure par défaut, `abs_max` en option. Fait dans `b626f7c`. |
| `assume_sym=True` + tangente cohérente poutre (1.3) | **Tranché** : honoré sans erreur ni avertissement (compromis de vitesse). La coque, elle, force toujours `False` (`_shell_tangent.py:72`) : asymétrie de traitement à garder ou à aligner. |
| Repère coque (1.1) | **Tranché** : fait dans `b626f7c`. |
| Cisaillement transverse coque (3.1) | Implémenter la parabole, ou documenter le `G·gamma` uniforme. |
| Pénalité de drilling figée (2.1) | Acceptable sous plasticité ? À trancher, puis entrée CHANGELOG. |
| Flambement et modal | Refuser la tangente non symétrique, ou documenter. |
| Mesure d'intégration | L'aire courante est-elle la loi voulue pour une coque corotationnelle à petites déformations ? L'aire de référence supprimerait le terme `δ(dA)/dA` et une part de l'asymétrie. |

Questions théoriques restées sans réponse :

- L'ajustement atan2 de `_kinematics` est-il équivalent à la SVD avec correction de réflexion de `_compute_local_dof` dans tous les cas, y compris covariance quasi dégénérée ?
- La linéarisation par `_log_derivative` reste-t-elle valide pour des rotations locales proches de π, et quelle borne documenter ?

---

## Effet de bord de la revue

Pendant la revue, la passe `/code-review` a importé fedoo une fois pour reproduire 1.2, ce qui a déclenché un build/install cmake de simcoon (install éditable) dans `/Users/ychemisky/Documents/GitHub/simcoon/build`. L'état de ce répertoire n'a pas été vérifié. La revue elle-même n'a rien modifié dans le dépôt ni posté sur la PR ; les correctifs sont venus ensuite, dans `b626f7c`.

Scripts de vérification de l'agent théorie (répertoire temporaire de session) : `check_shell_frame.py`, `check_formulas.py`, `5357828.diff` dans `/private/tmp/claude-192145983/-Users-ychemisky-Documents-GitHub-fedoo/5dfc49a7-1257-4ebf-a557-143962af34db/scratchpad/`.
