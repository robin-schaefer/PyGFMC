"""ClusterCPS in the incremental mode (``incremental=True``).

The per-walker state (patch indices and the log-ratios of every site flip and
edge flip) is updated through random moves of ``SpinHalf.move`` and compared
with a rebuild and with the ratios of the default path; the default guide
keeps its pytree, cache and HDF5 file; a short GFMC run reproduces exact
diagonalization.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from pygfmc import run
from pygfmc.engine.io import pytree_fingerprint
from pygfmc.hamiltonian import SpinHalf, chain, exact_diagonalization
from pygfmc.walkers import prepare_walkers_from_configs
from pygfmc.wavefunction import ClusterCPS

L = 8
EDGES = np.asarray(chain(L).edges)
# patches of 3 and of 4 consecutive sites: two groups, the second with one table per patch
P3 = np.array([[i, (i + 1) % L, (i + 2) % L] for i in range(L)])
P4 = np.array([[i, (i + 1) % L, (i + 2) % L, (i + 3) % L] for i in range(L)])
MIRROR3 = np.array([[0, 1, 2], [2, 1, 0]])

MODELS = {
    "site flips (TFIM)": dict(J_z=-1.0, h_x=0.8),
    "edge flips (XXZ)": dict(J_x=-1.0, J_y=-1.0, J_z=0.5),
    "site and edge flips": dict(J_x=-0.6, J_y=-0.6, J_z=0.4, h_x=0.5, h_z=0.2),
}


def _model(name):
    return SpinHalf.create(EDGES, N=L, **MODELS[name])


def _guide(incremental, parity=False, seed=0):
    groups = [dict(clusters=P3, symmetries=MIRROR3, parity=parity),
              dict(clusters=P4, shared=False, parity=parity)]
    return ClusterCPS(groups, init="gaussian", seed=seed, incremental=incremental)


def _scaled(guide, factor=30.0):
    """The guide with amplitudes scaled up, so the ratios are O(1)."""
    leaves, tree = jax.tree_util.tree_flatten(guide)
    out = jax.tree_util.tree_unflatten(tree, leaves)
    out.groups = tuple(g._replace(amplitudes=g.amplitudes * factor) for g in guide.groups)
    return out


@pytest.mark.parametrize("model", MODELS)
def test_spin_half_move_matches_generate_state(model):
    H = _model(model)
    x = jnp.asarray(np.random.default_rng(1).choice([-1.0, 1.0], L), jnp.float32)
    for idx in range(H.M_total):
        sites, deltas = H.move(x, jnp.int32(idx))
        moved = x.at[sites[0]].add(deltas[0]).at[sites[1]].add(deltas[1])
        np.testing.assert_array_equal(np.asarray(moved), np.asarray(H.generate_state(x, jnp.int32(idx))))


@pytest.mark.parametrize("parity", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_incremental_state_follows_the_moves(model, parity):
    """After 300 random moves the updated state equals a rebuild within float
    rounding, and its ratios equal those of the default path and of log_psi."""
    H = _model(model)
    guide = _scaled(_guide(True, parity))
    plain = _scaled(_guide(False, parity))
    cache, cache0 = guide.build_cache(H), plain.build_cache(H)
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.choice([-1.0, 1.0], L), jnp.float32)
    state = guide.init_state(x, cache)
    upd = jax.jit(lambda s, x, i: guide.update_state(s, x, *H.move(x, i), cache))
    for _ in range(300):
        idx = jnp.int32(rng.integers(1, H.M_total))
        state = upd(state, x, idx)
        x = H.generate_state(x, idx)
    fresh = guide.init_state(x, cache)
    for a, b in zip(state[0], fresh[0]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_allclose(state[1], fresh[1], atol=1e-4)
    np.testing.assert_allclose(state[2], fresh[2], atol=1e-4)
    ld = np.asarray(guide.log_diff_from_operator(x, H, cache, state=state))
    np.testing.assert_allclose(ld, np.asarray(plain.log_diff_from_operator(x, H, cache0)), atol=1e-4)
    _, new = H.get_rates(x, return_configs=True)
    np.testing.assert_allclose(ld, np.asarray(plain.log_psi(new) - plain.log_psi(x)), atol=1e-4)


def test_state_of_another_operator_is_not_used():
    """A measurement operator with another layout gets the default ratios."""
    H, op = _model("site flips (TFIM)"), _model("edge flips (XXZ)")
    guide = _scaled(_guide(True))
    x = jnp.asarray(np.random.default_rng(2).choice([-1.0, 1.0], L), jnp.float32)
    state = guide.init_state(x, guide.build_cache(H))
    np.testing.assert_array_equal(
        np.asarray(guide.log_diff_from_operator(x, op, guide.build_cache(op), state=state)),
        np.asarray(guide.log_diff_from_operator(x, op, guide.build_cache(op))))


def test_default_guide_is_unchanged(tmp_path):
    """incremental=False keeps the pytree (and content hash), the cache and
    the HDF5 file of a guide built without the flag; the flag round-trips."""
    a, b = _guide(False), ClusterCPS([dict(clusters=P3, symmetries=MIRROR3, parity=False),
                                      dict(clusters=P4, shared=False, parity=False)],
                                     init="gaussian", seed=0)
    assert pytree_fingerprint(a) == pytree_fingerprint(b)
    assert pytree_fingerprint(_guide(True)) != pytree_fingerprint(a)
    assert jax.tree_util.tree_structure(a) == jax.tree_util.tree_structure(b)
    assert all(g.inc_site is None and g.inc_edge is None
               for g in a.build_cache(_model("site and edge flips")).groups)
    a.save(str(tmp_path / "a.h5"))
    import h5py
    with h5py.File(str(tmp_path / "a.h5"), "r") as f:
        assert "incremental" not in f["cps"].attrs
    assert not ClusterCPS.load(str(tmp_path / "a.h5")).incremental
    _guide(True).save(str(tmp_path / "b.h5"))
    assert ClusterCPS.load(str(tmp_path / "b.h5")).incremental
    rebuilt = jax.tree_util.tree_unflatten(*reversed(jax.tree_util.tree_flatten(_guide(True))))
    assert rebuilt.incremental


def test_incremental_mode_needs_the_incremental_cache():
    H = _model("site flips (TFIM)")
    x = jnp.ones(L, jnp.float32)
    with pytest.raises(ValueError, match="incremental"):
        _guide(True).init_state(x, _guide(False).build_cache(H))


@pytest.mark.parametrize("model", ["site flips (TFIM)", "edge flips (XXZ)"])
def test_gfmc_matches_ed_in_the_incremental_mode(model):
    H = _model(model)
    E0 = float(exact_diagonalization(H, number_of_states=1)[0][0])
    guide = _scaled(_guide(True), 5.0)
    x0 = np.where(np.arange(L) % 2 == 0, 1.0, -1.0)       # S^z = 0 for the XXZ chain
    walkers = prepare_walkers_from_configs(jnp.asarray(np.tile(x0, (256, 1)), jnp.float32))
    _, energy, _, _, _ = run(walkers, 1500, H, step_size=0.25, guide=guide, p_array=[2, 8],
                             rng_key=jax.random.PRNGKey(0), warmup_steps=300, verbosity=0)
    assert abs(energy[8] - E0) / L < 0.01
