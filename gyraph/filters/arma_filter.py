"""
Copyright © 2026 Chun Hei Michael Chan, MIPLab EPFL

arma_filter.py
─────────────────────────────
Autoregressive moving average (ARMA) graph filters, for undirected as well as
directed graphs.

A polynomial (FIR) filter multiplies every graph frequency by a polynomial of
that frequency. An ARMA filter uses a *ratio* of two polynomials instead,

                     b_0 + b_1 λ + ... + b_Q λ^Q
        response(λ) = ─────────────────────────── ,
                     a_0 + a_1 λ + ... + a_P λ^P

which can follow a sharp desired response (a step, for instance) with far
fewer coefficients than a polynomial of the same total order. The price is
that the coefficients no longer come out of a single least squares solve, so
this module implements the three design strategies of the reference below.

Applying the filter never builds the ratio explicitly: with
P = Σ a_p S^p and Q = Σ b_q S^q, the output y of an input x solves the linear
system P y = Q x.

Reference
---------
J. Liu, E. Isufi and G. Leus, "Filter Design for Autoregressive Moving Average
Graph Filters", IEEE Transactions on Signal and Information Processing over
Networks, vol. 5, no. 1, pp. 47-60, March 2019.
Equation and algorithm numbers in the comments below refer to that paper.

Undirected and directed graphs are handled by the same code: the only
difference is that the graph frequencies are real in the first case and
complex in the second, which the least squares step below takes care of.
"""

from typing import Optional, Tuple

from gyraph.utils import np
from .graph_filter import GraphFilter


# ══════════════════════════════════════════════════════════════════════════════
# Small helpers shared by the design methods
# ══════════════════════════════════════════════════════════════════════════════


def _vandermonde(frequencies: np.ndarray, n_columns: int) -> np.ndarray:
    """
    The matrix Ψ with entries [Ψ]_{n,k} = λ_n^k, for k = 0 ... n_columns - 1.

    Multiplying this matrix by a coefficient vector evaluates the
    corresponding polynomial at every graph frequency at once.

    Parameters
    ----------
    frequencies : (N,) array
        The graph frequencies, real (undirected) or complex (directed).
    n_columns : int
        Number of columns, i.e. the polynomial order plus one.

    Returns
    -------
    (N, n_columns) complex array
    """
    powers = np.zeros((frequencies.shape[0], n_columns), dtype=complex)
    for k in range(n_columns):
        powers[:, k] = frequencies**k
    return powers


def _reciprocal(values: np.ndarray, rho: float) -> np.ndarray:
    """
    Element-wise 1 / (values + rho), the vector γ of equation (27).

    The small offset rho keeps the division finite in the unlucky case where a
    denominator vanishes at some graph frequency, exactly as the paper
    suggests.
    """
    return 1.0 / (values + rho)


def _real_least_squares(
    matrix: np.ndarray, target: np.ndarray, rcond: float
) -> np.ndarray:
    """
    Least squares solution of `matrix @ z = target` over **real** vectors z.

    On a directed graph the frequencies are complex, so both the matrix and
    the target are complex, yet the filter coefficients have to be real for the
    filter to turn real signals into real signals. Propositions 2 to 4 of the
    paper show that the optimal coefficients are indeed real; splitting every
    equation into its real and its imaginary part, and stacking the two halves,
    is the direct way to obtain them.

    Parameters
    ----------
    matrix : (N, K) complex array
    target : (N,) complex array
    rcond : float
        Cutoff for small singular values, as in `np.linalg.lstsq`.

    Returns
    -------
    (K,) real array
    """
    stacked_matrix = np.concatenate([matrix.real, matrix.imag], axis=0)
    stacked_target = np.concatenate([np.real(target), np.imag(target)], axis=0)
    solution, *_ = np.linalg.lstsq(stacked_matrix, stacked_target, rcond=rcond)
    return solution


def _solve_with_leading_one(
    left: np.ndarray, right: np.ndarray, rcond: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve `min || left @ a - right @ b ||` with the first entry of a fixed to one.

    Multiplying a and b by the same number leaves the filter unchanged, so the
    paper removes that ambiguity by setting a_0 = 1. Here the constraint is
    applied by moving the first column of `left` to the right hand side, which
    leaves an ordinary least squares problem in the remaining unknowns.

    Returns
    -------
    (a, b) : the denominator and numerator coefficients, both real.
    """
    design = np.concatenate([left[:, 1:], -right], axis=1)
    free_coefficients = _real_least_squares(design, -left[:, 0], rcond)

    n_denominator = left.shape[1] - 1
    a = np.concatenate([[1.0], free_coefficients[:n_denominator]])
    b = free_coefficients[n_denominator:]
    return a, b


# ══════════════════════════════════════════════════════════════════════════════
# The filter
# ══════════════════════════════════════════════════════════════════════════════


class ARMAFilter(GraphFilter):
    """
    An autoregressive moving average graph filter, designed to match a desired
    frequency response.

    It is used like the polynomial filters of this package:

        arma = ARMAFilter(graph, order=10)
        filtered = arma.apply(signal, kernel)

    where `kernel` holds the desired response, one value per graph frequency.
    The method `get_polynomial_coefficients` is provided with the same
    signature as in `PolynomialFilter`, so code written for the polynomial
    filters works unchanged with this one.

    Parameters
    ----------
    graph : Graph
        The graph, carrying the shift operator in `graph.operator`.
    order : int, optional
        Total number of coefficients to spend, split evenly between the
        denominator (P) and the numerator (Q). Defaults to sqrt(N), as in
        `PolynomialFilter`.
    denominator_order, numerator_order : int, optional
        Set P and Q by hand instead. When given, they override `order` and the
        `deg` argument of the methods below.
    method : {"iterative", "prony_projection", "prony"}
        How the coefficients are found, see `design`. The default is the most
        accurate of the three.
    n_iter : int
        Number of iterations for `method="iterative"`.
    tol : float
        The iteration stops once the error stops improving by this much.
    rho : float
        The small offset of equation (27) that guards the divisions.
    solver : {"direct", "cg"}
        How `apply` solves the linear system P y = Q x. "direct" is exact,
        "cg" is the iterative scheme of Algorithm 1, cheaper on large graphs
        but only as accurate as `solver_tol` and the conditioning allow.
    solver_n_iter, solver_tol : int, float
        Iteration budget and tolerance of the "cg" solver.
    scale_operator : float, optional
        Divide the shift operator (and its frequencies) by this number before
        designing. Useful to keep the powers of large operators in range.
    """

    def __init__(
        self,
        graph,
        name=None,
        params=None,
        order: Optional[int] = None,
        denominator_order: Optional[int] = None,
        numerator_order: Optional[int] = None,
        method: str = "iterative",
        n_iter: int = 20,
        tol: float = 1e-9,
        rho: float = 1e-12,
        solver: str = "direct",
        solver_n_iter: int = 1000,
        solver_tol: float = 1e-8,
        scale_operator: Optional[float] = None,
    ):
        super().__init__(graph, name=name, params=params)
        self.name = "ARMAFilter"

        if method not in ("prony", "prony_projection", "iterative"):
            raise ValueError(
                "method must be one of 'prony', 'prony_projection', 'iterative'."
            )
        if solver not in ("direct", "cg"):
            raise ValueError("solver must be either 'direct' or 'cg'.")

        self.params["order"] = (
            int(np.sqrt(self.graph.N)) if order is None else int(order)
        )
        self.params["denominator_order"] = denominator_order
        self.params["numerator_order"] = numerator_order
        self.params["method"] = method
        self.params["n_iter"] = n_iter
        self.params["tol"] = tol
        self.params["rho"] = rho
        self.params["solver"] = solver
        self.params["solver_n_iter"] = solver_n_iter
        self.params["solver_tol"] = solver_tol

        scale = 1.0 if scale_operator is None else float(scale_operator)
        self.shift_operator = self.graph.operator.M / scale
        self.eigenvalues = self.graph.operator.V / scale

        # Undirected graphs give real graph frequencies, directed ones give
        # complex frequencies that come in conjugate pairs. This is the only
        # difference the design methods below care about.
        self.has_complex_spectrum = bool(np.abs(self.eigenvalues.imag).max() > 1e-12)

    # ──────────────────────────────────────────────────────────────────────
    # Design: finding the coefficients
    # ──────────────────────────────────────────────────────────────────────

    def design(
        self,
        kernel: np.ndarray,
        deg: Optional[int] = None,
        rcond: float = 1e-8,
        frequencies: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find the ARMA coefficients that best match a desired response.

        Three strategies are available, chosen by `method` at construction:

        "prony"
            One least squares solve on the *modified* error of equation (14),
            which is what makes the problem linear. Cheapest, least accurate.
        "prony_projection"
            Equations (21) and (22). The denominator is found after projecting
            the numerator basis away, then the numerator is found from the
            *true* error. Usually more accurate than "prony", at the same cost
            order.
        "iterative"
            Algorithm 2, a Steiglitz-McBride style iteration that minimises the
            true error directly, starting from the "prony_projection"
            solution. The most
            accurate, and the most expensive. This is the default.

        Parameters
        ----------
        kernel : (N,) array
            The desired response, one value per graph frequency.
        deg : int, optional
            Total number of coefficients to spend for this call, split evenly
            between denominator and numerator. Defaults to `order`, and is
            ignored when `denominator_order` / `numerator_order` were given.
        rcond : float
            Cutoff for small singular values in the least squares solves.
        frequencies : (N,) array, optional
            Design on these graph frequencies instead of the graph's own ones,
            for instance the grid returned by `universal_frequencies`.

        Returns
        -------
        (a, b) : the denominator and numerator coefficients, both real, with
        a[0] equal to one.
        """
        kernel = np.asarray(kernel).reshape(-1)
        if frequencies is None:
            frequencies = self.eigenvalues
        if kernel.shape[0] != frequencies.shape[0]:
            raise ValueError(
                "The kernel must hold one value per graph frequency "
                f"({frequencies.shape[0]}), got {kernel.shape[0]}."
            )

        n_denominator, n_numerator = self.orders(deg)
        psi_denominator = _vandermonde(frequencies, n_denominator + 1)
        psi_numerator = _vandermonde(frequencies, n_numerator + 1)

        method = self.params["method"]
        if method == "prony":
            return self._prony(kernel, psi_denominator, psi_numerator, rcond)
        if method == "prony_projection":
            return self._prony_projection(kernel, psi_denominator, psi_numerator, rcond)
        return self._iterative(kernel, psi_denominator, psi_numerator, rcond)

    def orders(self, deg: Optional[int] = None) -> Tuple[int, int]:
        """
        The two filter orders: P for the denominator, Q for the numerator.

        Unless they were set by hand, the total budget is split evenly between
        the two, following the paper's observation that the best accuracy for a
        given budget is reached with P + Q at most that budget.
        """
        if self.params["denominator_order"] is not None:
            return (
                int(self.params["denominator_order"]),
                int(self.params["numerator_order"]),
            )

        budget = int(self.params["order"] if deg is None else deg)
        budget = max(budget, 2)  # at least one coefficient on each side
        return budget // 2, budget - budget // 2

    def _prony(self, kernel, psi_denominator, psi_numerator, rcond):
        """
        Prony's least squares, equation (18).

        The true error of equation (13) is a ratio and therefore awkward to
        minimise. Multiplying it by the denominator gives the modified error of
        equation (14), which is linear in the coefficients and solvable in one
        shot.
        """
        weighted_denominator = psi_denominator * kernel[:, None]
        return _solve_with_leading_one(weighted_denominator, psi_numerator, rcond)

    def _prony_projection(self, kernel, psi_denominator, psi_numerator, rcond):
        """
        Prony's projection, equations (21) and (22).

        The denominator coefficients are found first, after projecting the
        modified error onto everything the numerator basis *cannot* represent,
        which removes the numerator from the problem without changing the
        answer for the denominator. The numerator coefficients are then read
        off the true error, which is what makes this more accurate than
        `_prony`.
        """
        # Projector onto the orthogonal complement of the numerator basis.
        identity = np.eye(psi_numerator.shape[0])
        projector = identity - psi_numerator @ np.linalg.pinv(
            psi_numerator, rcond=rcond
        )
        weighted_denominator = projector @ (psi_denominator * kernel[:, None])

        # The denominator alone, with its first coefficient fixed to one.
        free_coefficients = _real_least_squares(
            weighted_denominator[:, 1:], -weighted_denominator[:, 0], rcond
        )
        a = np.concatenate([[1.0], free_coefficients])

        # The numerator, now from the true error of equation (22).
        gamma = _reciprocal(psi_denominator @ a, self.params["rho"])
        b = _real_least_squares(psi_numerator * gamma[:, None], kernel, rcond)
        return a, b

    def _iterative(self, kernel, psi_denominator, psi_numerator, rcond):
        """
        The iterative approach, Algorithm 2.

        Prony's methods minimise the modified error; this one goes after the
        true error by repeatedly re-weighting the problem with the reciprocal
        of the denominator found so far. It starts from the `_prony_projection`
        solution, which the paper suggests as an initial condition.

        The iteration is not guaranteed to converge, so the best set of
        coefficients seen along the way is the one returned, as Remark 1 of the
        paper recommends. Since the starting point takes part in that
        comparison, this method never does worse than `_prony_projection`.
        """
        a, b = self._prony_projection(kernel, psi_denominator, psi_numerator, rcond)
        best_error = self._response_error(kernel, psi_denominator, psi_numerator, a, b)
        best = (a, b)
        previous_error = best_error

        for _ in range(int(self.params["n_iter"])):
            gamma = _reciprocal(psi_denominator @ a, self.params["rho"])

            # H and B of equation (29): the same two bases, re-weighted.
            weighted_denominator = psi_denominator * kernel[:, None] * gamma[:, None]
            weighted_numerator = psi_numerator * gamma[:, None]
            a, b = _solve_with_leading_one(
                weighted_denominator, weighted_numerator, rcond
            )

            error = self._response_error(kernel, psi_denominator, psi_numerator, a, b)
            if error < best_error:
                best_error, best = error, (a, b)
            if abs(previous_error - error) < self.params["tol"]:
                break
            previous_error = error

        return best

    def _response_error(self, kernel, psi_denominator, psi_numerator, a, b):
        """How far the designed response sits from the desired one."""
        gamma = _reciprocal(psi_denominator @ a, self.params["rho"])
        return float(np.linalg.norm(kernel - (psi_numerator @ b) * gamma))

    # ──────────────────────────────────────────────────────────────────────
    # Reading the designed filter
    # ──────────────────────────────────────────────────────────────────────

    def frequency_response(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        The response of the filter at every graph frequency, equation (8).
        """
        psi_denominator = _vandermonde(self.eigenvalues, len(a))
        psi_numerator = _vandermonde(self.eigenvalues, len(b))
        gamma = _reciprocal(psi_denominator @ a, self.params["rho"])
        return (psi_numerator @ b) * gamma

    def is_stable(self, a: np.ndarray, tolerance: float = 1e-10) -> bool:
        """
        Whether the designed filter is stable, see Section III-A.

        The filter is stable when its denominator never vanishes on the graph
        frequencies. The design step ignores that condition because it is not
        convex, so the paper suggests simply checking it afterwards.
        """
        denominator = _vandermonde(self.eigenvalues, len(a)) @ a
        return bool(np.abs(denominator).min() > tolerance)

    def get_polynomial_coefficients(
        self, kernel: np.ndarray, deg: Optional[int] = None, rcond: float = 1e-8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Design the filter and hand it back as a (matrix, coefficients) pair,
        the form the polynomial filters of this package use.

        The product `vdm @ coefs` is the ARMA frequency response of equation
        (8): the matrix holds the numerator basis already divided by the
        denominator, and the coefficients are the numerator coefficients b.
        Code written against `PolynomialFilter.get_polynomial_coefficients`
        therefore works with this filter without a change.

        The denominator coefficients do not fit in that pair, so they are kept
        on the filter as `self.denominator_coefficients` after each call.

        Returns
        -------
        (vdm, coefs) : the weighted basis and the numerator coefficients.
        """
        a, b = self.design(kernel, deg=deg, rcond=rcond)
        self.denominator_coefficients = a
        self.numerator_coefficients = b

        psi_denominator = _vandermonde(self.eigenvalues, len(a))
        psi_numerator = _vandermonde(self.eigenvalues, len(b))
        gamma = _reciprocal(psi_denominator @ a, self.params["rho"])
        return psi_numerator * gamma[:, None], b

    def universal_frequencies(self, n_points: Optional[int] = None) -> np.ndarray:
        """
        A grid of graph frequencies to design on when the real ones are unknown,
        see Section II-C ("universal filter design").

        Estimating the spectrum of a large graph is expensive, so the paper
        also designs filters on a fixed grid instead: the interval from zero to
        two for an undirected graph with a normalized Laplacian, and the
        complex unit disc for a directed graph with a normalized adjacency
        matrix. The directed grid is uniform in amplitude and in phase, and its
        points come in complex conjugate pairs, so that the coefficients stay
        real.

        Pass the result as the `frequencies` argument of `design`, together
        with a kernel sampled on the same grid.
        """
        if n_points is None:
            n_points = self.graph.N

        if not self.has_complex_spectrum:
            return np.linspace(0.0, 2.0, n_points).astype(complex)

        n_rings = max(int(np.sqrt(n_points / 2)), 1)
        n_angles = max(n_points // (2 * n_rings), 1)
        radii = np.linspace(1.0 / n_rings, 1.0, n_rings)
        angles = np.linspace(0.0, np.pi, n_angles)

        upper_half = np.concatenate([radius * np.exp(1j * angles) for radius in radii])
        return np.concatenate([upper_half, np.conj(upper_half)])

    # ──────────────────────────────────────────────────────────────────────
    # Applying the filter to a signal
    # ──────────────────────────────────────────────────────────────────────

    def apply(
        self,
        signal: np.ndarray,
        kernel: np.ndarray,
        return_coefs: bool = False,
        rcond: float = 1e-8,
    ) -> np.ndarray:
        """
        Apply the filter to a signal on an undirected or directed graph.

        The filter matrix is never formed: as in Section III-B, the numerator
        is applied to the signal first, and the output is then found by solving
        the linear system of equation (12).

        Parameters
        ----------
        signal : (N,) array
            The signal to filter.
        kernel : (N,) array
            The desired response, one value per graph frequency.
        return_coefs : bool
            Also return the (a, b) coefficients that were designed.
        rcond : float
            Cutoff for small singular values in the design step.

        Returns
        -------
        The filtered signal, plus the coefficients if `return_coefs` is set.
        """
        a, b = self.design(kernel, rcond=rcond)

        numerator = self.matrix_polynomial(b)  # Q of equation (10)
        denominator = self.matrix_polynomial(a)  # P of equation (10)

        filtered = self._solve(denominator, numerator @ np.asarray(signal))

        if return_coefs:
            return filtered, (a, b)
        return filtered

    def arma_filter(
        self, kernel: np.ndarray, return_coefs: bool = False, rcond: float = 1e-8
    ) -> np.ndarray:
        """
        The filter written out as a dense matrix, equation (7).

        Mostly useful to inspect the filter; `apply` never needs this, and
        forming it costs a full matrix inversion.
        """
        a, b = self.design(kernel, rcond=rcond)
        graph_filter = np.linalg.solve(
            self.matrix_polynomial(a), self.matrix_polynomial(b)
        )

        if return_coefs:
            return graph_filter, (a, b)
        return graph_filter

    def matrix_polynomial(self, coefficients: np.ndarray) -> np.ndarray:
        """
        The matrix sum_k coefficients[k] S^k, equation (10).

        Each power is obtained from the previous one by a single multiplication
        with the shift operator, so the whole sum costs as many multiplications
        as there are coefficients.
        """
        power = np.eye(self.graph.N, dtype=self.shift_operator.dtype)
        result = coefficients[0] * power
        for coefficient in coefficients[1:]:
            power = power @ self.shift_operator
            result = result + coefficient * power
        return result

    def _solve(self, denominator: np.ndarray, right_hand_side: np.ndarray):
        """
        Solve `denominator @ y = right_hand_side` for the filter output.

        The direct solve is exact and is the sensible choice on the graph sizes
        used here. The "cg" option is the iterative scheme of Algorithm 1,
        which is cheaper on large sparse graphs: plain conjugate gradient
        assumes a symmetric system, which only holds on an undirected graph, so
        a directed graph uses its biconjugate variant instead.
        """
        if self.params["solver"] == "direct":
            return np.linalg.solve(denominator, right_hand_side)

        from inspect import signature

        from scipy.sparse.linalg import bicgstab, cg

        symmetric = np.allclose(denominator, denominator.T)
        iterative_solver = cg if symmetric else bicgstab

        # scipy renamed this argument from `tol` to `rtol` in version 1.12.
        accepted = signature(iterative_solver).parameters
        tolerance = "rtol" if "rtol" in accepted else "tol"

        solution, _ = iterative_solver(
            denominator,
            right_hand_side,
            maxiter=int(self.params["solver_n_iter"]),
            **{tolerance: self.params["solver_tol"]},
        )
        return solution

    def __repr__(self):
        return f"<Filter(name={self.name}, params={self.params})>"
