"""
Composition basis conversion for alumina-solubility and liquidus data.

Stored record: absolute mole fractions of KF, NaF, LiF, AlF3, Al2O3 (and NaCl
where present). Ratios such as CR and KR are derived, never primary.

Source definitions (as stated in each paper):
  - Yan et al. 2011 (Metall. Mater. Trans. B 42, 1065): CRt = (KF + NaF) / AlF3.
    LiF is not part of CRt. Main series are LiF-free.
  - Apisarov et al. 2010 (Russ. J. Electrochem. 46, 633): CR = (KF + NaF) / AlF3.
    Regression is written in these variables.
  - Peng et al. 2020 (JOM 72, 239) and Chen et al. 2020 include LiF in CR:
    CR = (NaF + KF + LiF) / AlF3. NOT implemented here until the Peng
    mol% basis (whole melt vs fluoride base) is confirmed from the paper.

Descriptor names:
  CR_all  = (KF + NaF + LiF) / AlF3   (all alkali)
  CRt_KNa = (KF + NaF) / AlF3         (K + Na only)
  KR      = KF / (KF + NaF)           (definition to be confirmed for Padamata 2024)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

# Molar masses, g/mol
MOLAR_MASS: Dict[str, float] = {
    "KF": 58.097,
    "NaF": 41.988,
    "LiF": 25.939,
    "AlF3": 83.976,
    "Al2O3": 101.961,
    "NaCl": 58.443,
}

SPECIES = tuple(MOLAR_MASS)


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

def _check_species(d: Mapping[str, float]) -> None:
    unknown = set(d) - set(MOLAR_MASS)
    if unknown:
        raise KeyError(f"Unknown species: {sorted(unknown)}")
    if any(v < 0 for v in d.values()):
        raise ValueError("Negative amounts are not allowed.")


def wt_to_mol(wt: Mapping[str, float]) -> Dict[str, float]:
    """Weight fractions (any scale) -> mole fractions summing to 1."""
    _check_species(wt)
    moles = {s: wt.get(s, 0.0) / MOLAR_MASS[s] for s in wt}
    total = sum(moles.values())
    if total <= 0:
        raise ValueError("Total amount is zero.")
    return {s: n / total for s, n in moles.items()}


def mol_to_wt(mol: Mapping[str, float]) -> Dict[str, float]:
    """Mole fractions (any scale) -> weight fractions summing to 1."""
    _check_species(mol)
    masses = {s: mol.get(s, 0.0) * MOLAR_MASS[s] for s in mol}
    total = sum(masses.values())
    if total <= 0:
        raise ValueError("Total amount is zero.")
    return {s: m / total for s, m in masses.items()}


def add_oxide_wt(base_wt: Mapping[str, float], al2o3_wt_pct: float) -> Dict[str, float]:
    """
    Add saturating Al2O3 to a base bath given in weight fractions.

    Saturation solubility is reported as wt% of the total melt, so the base is
    rescaled to (100 - Al2O3) wt% before adding Al2O3. Returns mole fractions of
    the full melt (the basis that must be used for the CSV).
    """
    if not 0.0 <= al2o3_wt_pct < 100.0:
        raise ValueError("Al2O3 wt% must be in [0, 100).")
    base_total = sum(base_wt.values())
    if base_total <= 0:
        raise ValueError("Base bath has zero mass.")
    f = (100.0 - al2o3_wt_pct) / 100.0
    full = {s: f * w / base_total for s, w in base_wt.items()}
    full["Al2O3"] = full.get("Al2O3", 0.0) + al2o3_wt_pct / 100.0
    return wt_to_mol(full)


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------

def _get(x: Mapping[str, float], s: str) -> float:
    return float(x.get(s, 0.0))


def cr_all(x: Mapping[str, float]) -> float:
    """CR_all = (KF + NaF + LiF) / AlF3."""
    alf3 = _get(x, "AlF3")
    if alf3 <= 0:
        raise ValueError("AlF3 must be positive to define CR.")
    return (_get(x, "KF") + _get(x, "NaF") + _get(x, "LiF")) / alf3


def cr_kna(x: Mapping[str, float]) -> float:
    """CRt_KNa = (KF + NaF) / AlF3, the Yan 2011 and Apisarov 2010 definition."""
    alf3 = _get(x, "AlF3")
    if alf3 <= 0:
        raise ValueError("AlF3 must be positive to define CR.")
    return (_get(x, "KF") + _get(x, "NaF")) / alf3


def kr(x: Mapping[str, float]) -> float:
    """KR = KF / (KF + NaF). Confirm definition against Padamata 2024 before use."""
    kna = _get(x, "KF") + _get(x, "NaF")
    if kna <= 0:
        raise ValueError("KF + NaF must be positive to define KR.")
    return _get(x, "KF") / kna


# ---------------------------------------------------------------------------
# Source definitions (CR as each source states it)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceBasis:
    name: str
    cr_definition: str  # "CRt_KNa" or "CR_all"
    cr_func: callable

    def cr(self, x: Mapping[str, float]) -> float:
        return self.cr_func(x)


YAN_2011 = SourceBasis("Yan2011", "CRt_KNa", cr_kna)
APISAROV_2010 = SourceBasis("Apisarov2010", "CRt_KNa", cr_kna)


# ---------------------------------------------------------------------------
# Round-trip: mole fractions -> source CR -> mole fractions
# ---------------------------------------------------------------------------

def mol_from_source_cr(
    source: SourceBasis,
    cr: float,
    kf_fraction_of_kna: float,
    lif: float = 0.0,
    al2o3: float = 0.0,
) -> Dict[str, float]:
    """
    Rebuild a bath from a source's CR value, a KF/(KF+NaF) split and the other
    stated components. Used only for round-trip checks.

    For Yan / Apisarov, CR = (KF + NaF)/AlF3, so AlF3 = (KF + NaF)/CR, and LiF
    enters only if the source's definition includes it (it does not here).
    """
    if source.cr_definition != "CRt_KNa":
        raise NotImplementedError("Only CRt_KNa sources are implemented.")
    if not 0.0 <= kf_fraction_of_kna <= 1.0:
        raise ValueError("kf_fraction_of_kna must be in [0, 1].")
    if cr <= 0:
        raise ValueError("CR must be positive.")

    kna = 1.0  # scale; normalised afterwards
    alf3 = kna / cr
    x = {
        "KF": kna * kf_fraction_of_kna,
        "NaF": kna * (1.0 - kf_fraction_of_kna),
        "AlF3": alf3,
        "LiF": lif,
        "Al2O3": al2o3,
    }
    total = sum(x.values())
    return {s: v / total for s, v in x.items()}


def check_round_trip(source: SourceBasis, tol: float = 1e-12) -> None:
    """
    Mole fractions -> source CR -> mole fractions must recover the original
    bath when the source's own variables are held fixed.
    """
    cases = [
        {"KF": 0.30, "NaF": 0.20, "AlF3": 0.50},
        {"KF": 0.10, "NaF": 0.25, "AlF3": 0.65},
        {"KF": 0.22, "NaF": 0.08, "AlF3": 0.70},
    ]
    for x0 in cases:
        x0 = {**{s: 0.0 for s in SPECIES}, **x0}
        total = sum(x0.values())
        x0 = {s: v / total for s, v in x0.items()}
        cr_val = source.cr(x0)
        kna = x0["KF"] + x0["NaF"]
        split = x0["KF"] / kna
        x1 = mol_from_source_cr(source, cr_val, split, lif=0.0, al2o3=x0["Al2O3"])
        for s in SPECIES:
            if abs(x0[s] - x1.get(s, 0.0)) > tol:
                raise AssertionError(
                    f"{source.name}: round-trip failed for {s}: "
                    f"{x0[s]} vs {x1.get(s, 0.0)}"
                )


def check_same_bath_across_sources(
    x: Mapping[str, float], sources: Iterable[SourceBasis]
) -> None:
    """
    Two sources reporting the same bath must give the same derived CR once
    both are placed on the same basis. Here: CR_all of the mole fractions must
    equal the CR each source computes when LiF is counted in that source's
    definition. Yan and Apisarov omit LiF, so for a LiF-free bath all agree.
    """
    x = {**{s: 0.0 for s in SPECIES}, **x}
    values = {src.name: src.cr(x) for src in sources if src.cr_definition == "CRt_KNa"}
    if not values:
        return
    ref = cr_all(x)
    if any(abs(v - ref) > 1e-12 for v in values.values()) and _lif_free(x):
        raise AssertionError(f"Sources disagree on the same LiF-free bath: {values}")


def _lif_free(x: Mapping[str, float]) -> bool:
    return _get(x, "LiF") == 0.0


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _run_self_tests() -> None:
    # 1. wt -> mol -> wt round trip
    wt = {"KF": 0.40, "NaF": 0.20, "AlF3": 0.33, "Al2O3": 0.05, "LiF": 0.02}
    mol = wt_to_mol(wt)
    back = mol_to_wt(mol)
    for s in wt:
        assert abs(back[s] - wt[s] / sum(wt.values())) < 1e-12, s

    # 2. Oxide addition: base is rescaled, Al2O3 wt% is of the total melt
    base = {"KF": 0.45, "NaF": 0.20, "AlF3": 0.35}
    full_mol = add_oxide_wt(base, 4.0)
    full_wt = mol_to_wt(full_mol)
    assert abs(full_wt["Al2O3"] - 0.04) < 1e-10, full_wt["Al2O3"]

    # 3. Source round trips
    check_round_trip(YAN_2011)
    check_round_trip(APISAROV_2010)

    # 4. Same bath, LiF-free, gives the same CR across Yan and Apisarov
    bath = {"KF": 0.30, "NaF": 0.20, "AlF3": 0.50}
    check_same_bath_across_sources(bath, [YAN_2011, APISAROV_2010])

    # 5. Descriptor sanity: CR_all equals CRt_KNa when LiF is zero
    assert abs(cr_all(bath) - cr_kna(bath)) < 1e-12
    assert abs(cr_kna(bath) - 1.0) < 1e-12  # (0.30+0.20)/0.50

    # 6. LiF changes CR_all but not Yan/Apisarov CR (documents the basis issue)
    with_li = {"KF": 0.30, "NaF": 0.20, "LiF": 0.10, "AlF3": 0.40}
    assert cr_all(with_li) > cr_kna(with_li)

    print("composition_basis: all self-tests passed")


if __name__ == "__main__":
    _run_self_tests()
