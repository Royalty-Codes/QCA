"""Simulated annealing of a cardinality/weight grid; optional QPU backend."""

from time import perf_counter
import logging

import numpy as np

from ..objectives import ObjectiveData
from ..qubo import build_qubo, qboost_div_qubo, qboost_qubo, qubo_energies, repair
from .common import BackendUnavailable, SolverResult, allocate_reads, unique_masks
from .exact import exact_minimum


def solve(data: ObjectiveData, seed: int, k_grid: list[int], weights: list[float],
          budget: int = 10_000, num_sweeps: int = 1000, lam: float = 2.0,
          qboost: bool = False, use_qpu: bool = False, chain_strength: float | None = None,
          compute_exact: bool = False, *, qboost_div: bool = False) -> SolverResult:
    """Keep every repaired read, with pre-repair feasibility and per-QUBO gaps."""
    start = perf_counter()
    try:
        import dimod
        from dwave.samplers import SimulatedAnnealingSampler
    except ImportError as exc:
        raise BackendUnavailable(f"Annealing skipped: missing dependency ({exc})") from exc
    if use_qpu:
        if data.N > 25:
            raise BackendUnavailable("QPU skipped: N must be <= 25")
        try:
            from dwave.system import DWaveSampler, EmbeddingComposite
            sampler = EmbeddingComposite(DWaveSampler())
        except Exception as exc:
            raise BackendUnavailable(f"QPU skipped: no working D-Wave configuration/token ({exc})") from exc
    else:
        sampler = SimulatedAnnealingSampler()
    grid = [(k, t) for k in k_grid for t in ([1.0] if qboost else weights)]
    reads = allocate_reads(budget, len(grid))
    rng = np.random.default_rng(seed)
    candidates, diagnostics = [], []
    feasible_total = total = 0
    try:
        for (k, t), R in zip(grid, reads):
            if qboost_div:
                Q, offset = qboost_div_qubo(data.P, data.y, data.red, k, t, 1 - t, lam)
            elif qboost:
                Q, offset = qboost_qubo(data.P, data.y, k, lam)
            else:
                Q, offset = build_qubo(data.err, data.red, k, t, 1 - t, lam)
            bqm = dimod.BinaryQuadraticModel.from_qubo(Q, offset)
            if use_qpu:
                # A configurable scale based on the actual BQM; record it for review.
                strength = chain_strength
                if strength is None:
                    from dwave.embedding.chain_strength import uniform_torque_compensation
                    strength = uniform_torque_compensation(bqm, prefactor=1.5)
                samples = sampler.sample(bqm, num_reads=R, chain_strength=strength, return_embedding=True)
            else:
                samples = sampler.sample(bqm, num_reads=R, num_sweeps=num_sweeps,
                                         seed=int(rng.integers(0, 2**31 - 1)))
            order = [samples.variables.index(i) for i in range(data.N)]
            raw = samples.record.sample[:, order].astype(bool)
            occurrences = samples.record.num_occurrences
            n_reads = int(occurrences.sum())
            feasible = int(occurrences[raw.sum(axis=1) == k].sum())
            repaired = [x.copy() if x.sum() == k else repair(x, k, Q) for x in raw]
            candidates.extend(repaired)
            best_energy = float(qubo_energies(np.array(repaired), Q, offset).min())
            record = {"k": k, "w_acc": t, "lam": lam, "reads": n_reads,
                      "feasible_rate": feasible / n_reads, "best_energy": best_energy}
            if compute_exact and data.N <= 16:
                _, exact_energy = exact_minimum(Q, offset, data.N)
                record.update(exact_energy=exact_energy, opt_gap=max(0.0, best_energy - exact_energy))
            if use_qpu:
                embedding = samples.info.get("embedding_context", {}).get("embedding", {})
                record.update(chain_strength=float(strength), embedding_size=sum(map(len, embedding.values())))
                if "chain_break_fraction" in samples.record.dtype.names:
                    record["chain_break_fraction"] = float(np.average(samples.record.chain_break_fraction, weights=occurrences))
            diagnostics.append(record)
            total += n_reads
            feasible_total += feasible
    except Exception as exc:
        if use_qpu:
            raise BackendUnavailable(f"QPU skipped after backend failure: {exc}") from exc
        raise
    finally:
        if use_qpu and hasattr(sampler, "close"):
            try:
                sampler.close()
            except Exception as exc:
                logging.getLogger(__name__).warning("QPU connection cleanup failed: %s", exc)
    return SolverResult(unique_masks(candidates), total, perf_counter() - start,
                        feasible_total / total, {"qubos": diagnostics, "lam": lam,
                        "evaluation_unit": "QUBO reads", "backend": "qpu" if use_qpu else "simulated"})
