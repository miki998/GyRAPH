"""
Copyright © 2026 Chun Hei Michael Chan, MIPLab EPFL

Properties the diffusion-advection paper relies on.

Each test below pins a statement the paper makes about the operators, so that
a change in the library that quietly breaks one of the published figures fails
here first. The properties are checked against closed forms rather than against
stored numbers, so the tests stay readable and do not need refreshing.
"""

import unittest

import numpy as np

from gyraph.graphs import Graph
from gyraph.graphs.basic_graphs import create_cycle_graph
from gyraph.graphs.physical_graphs import create_torus_vortex_graph


def cycle_operator(n=32, direction=1):
    G, pos = create_cycle_graph(n, direction)
    graph = Graph(G=G, pos=pos)
    graph.set_operator("advection_diffusion")
    return graph.operator


class TestHeatAndTransportKernels(unittest.TestCase):
    """Section III: g_t(L_o) = exp(-alpha Lambda_R), g_t(L_up) = exp(-j alpha Lambda_I)."""

    def setUp(self):
        self.alpha = 0.01
        self.op = cycle_operator()

    def test_heat_kernel_is_the_exponential(self):
        # Not the first-order form 1 - alpha Re(V): on the figures' time scales
        # the two disagree, and only the exponential composes over time.
        expected = np.exp(-self.alpha * self.op.V.real)
        np.testing.assert_allclose(self.op.heat_kernel(self.alpha), expected)

    def test_transport_kernel_is_the_exponential(self):
        expected = np.exp(-1j * self.alpha * self.op.V.imag)
        np.testing.assert_allclose(self.op.transport_kernel(self.alpha), expected)

    def test_transport_kernel_only_rotates_phase(self):
        # The paper's claim for Fig. 3: transport leaves every GFT magnitude
        # untouched, so the transported spectra coincide across time.
        kernel = self.op.transport_kernel(self.alpha)
        np.testing.assert_allclose(np.abs(kernel), np.ones_like(np.abs(kernel)))

    def test_heat_kernel_attenuates_and_never_amplifies(self):
        kernel = self.op.heat_kernel(self.alpha)
        self.assertTrue(np.all(np.abs(kernel) <= 1.0 + 1e-12))

    def test_combined_kernel_keeps_its_first_order_form(self):
        # Pinned deliberately, and it is NOT exp(-alpha L): heat_transport_kernel
        # is still the first-order form 1 - (alpha Re(V) + j beta Im(V)), while
        # the two separate kernels above are exponentials. The published figures
        # were produced with exactly this mix, so changing it here would move
        # them; it is recorded rather than corrected.
        shift = self.alpha * self.op.V.real + 1j * self.alpha * self.op.V.imag
        np.testing.assert_allclose(
            self.op.heat_transport_kernel(self.alpha, self.alpha), 1 - shift
        )

    def test_combined_kernel_differs_from_the_product_of_its_parts(self):
        # Guards the statement above: if someone later switches the combined
        # kernel to the exponential, this test fails and the figures that use
        # it have to be regenerated on purpose.
        combined = self.op.heat_transport_kernel(self.alpha, self.alpha)
        product = self.op.heat_kernel(self.alpha) * self.op.transport_kernel(self.alpha)
        self.assertFalse(np.allclose(combined, product))

    def test_time_composition(self):
        # Applying the kernel for t twice equals applying it once for 2t.
        once = self.op.heat_kernel(2 * self.alpha)
        twice = self.op.heat_kernel(self.alpha) ** 2
        np.testing.assert_allclose(once, twice)


class TestCommutatorNorm(unittest.TestCase):
    """Supplementary Table I reports this quantity per graph."""

    def test_zero_on_a_symmetric_graph(self):
        # A symmetric operator is normal, so the commutator vanishes. Built
        # from an adjacency matrix directly: create_cycle_graph is directed for
        # every one of its graph types.
        ring = np.roll(np.eye(16), 1, axis=1)
        graph = Graph(adj_matrix=ring + ring.T, debug=False)
        graph.set_operator("advection_diffusion")
        self.assertAlmostEqual(float(graph.operator.commutator_norm()), 0.0, places=10)

    def test_bounded_and_finite_on_a_directed_cycle(self):
        value = float(cycle_operator().commutator_norm())
        self.assertTrue(np.isfinite(value))
        self.assertGreaterEqual(value, 0.0)


class TestVortexGraphWeights(unittest.TestCase):
    """Section VI-A: where support and vortex edges overlap the weights sum to 2."""

    def setUp(self):
        self.G, _ = create_torus_vortex_graph(10, 3)

    def test_every_edge_carries_an_explicit_weight(self):
        missing = [e for e in self.G.edges if "weight" not in self.G.edges[e]]
        self.assertEqual(missing, [])

    def test_weights_are_one_or_two(self):
        self.assertEqual(
            sorted({self.G.edges[e]["weight"] for e in self.G.edges}), [1, 2]
        )

    def test_overlap_actually_happens(self):
        # If no edge reached weight 2 the vortex would be indistinguishable
        # from the plain torus, and Fig. 2b would show no flow.
        doubled = [e for e in self.G.edges if self.G.edges[e]["weight"] == 2]
        self.assertGreater(len(doubled), 0)

    def test_graph_is_genuinely_directed(self):
        A = np.asarray(
            __import__("networkx").to_numpy_array(self.G, weight="weight"), dtype=float
        )
        self.assertFalse(np.allclose(A, A.T))


class TestAdvectionDominance(unittest.TestCase):
    """The split used to colour the spectrum in Fig. 2c."""

    def setUp(self):
        self.op = cycle_operator()

    def test_scores_are_non_negative_and_finite(self):
        score = self.op.advection_score()
        self.assertEqual(score.shape, self.op.V.shape)
        self.assertTrue(np.all(np.isfinite(score)))
        self.assertTrue(np.all(score >= 0.0))

    def test_threshold_methods_all_return_a_finite_number(self):
        for method in (
            "spectrum",
            "operator",
            "operator_z",
            "directionality",
            "edge_count",
        ):
            with self.subTest(method=method):
                self.assertTrue(np.isfinite(self.op.dominance_threshold(method)))

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            self.op.dominance_threshold("gibberish")

    def test_dominance_agrees_with_an_explicit_threshold(self):
        threshold = self.op.dominance_threshold("spectrum")
        np.testing.assert_array_equal(
            self.op.process_dominance(threshold=threshold),
            self.op.advection_score() >= threshold,
        )


class TestDeterminism(unittest.TestCase):
    """Reruns must agree: the figures are regenerated from scratch."""

    def test_operator_is_reproducible(self):
        first, second = cycle_operator(), cycle_operator()
        np.testing.assert_array_equal(first.M, second.M)
        np.testing.assert_array_equal(first.V, second.V)
        np.testing.assert_array_equal(
            first.heat_kernel(0.01), second.heat_kernel(0.01)
        )


if __name__ == "__main__":
    unittest.main()
