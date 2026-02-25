import unittest

import torch


def _make_spd(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    a = torch.randn(n, n, dtype=dtype)
    return a @ a.t() + 0.25 * torch.eye(n, dtype=dtype)


def _solve_right_spd(b: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    # Solve X H = B for X (row-wise right solve with SPD H).
    lh = torch.linalg.cholesky(h)
    return torch.cholesky_solve(b.t(), lh).t()


class TestPairWhiteningEquivalence(unittest.TestCase):
    def test_direct_block_vs_whiten_row_map_back(self) -> None:
        torch.manual_seed(0)

        cin = 19
        g_block = _make_spd(2)
        h = _make_spd(cin)
        b = torch.randn(2, cin, dtype=torch.float64)

        # Direct 2x2 block solve for G_B * Delta * H = B.
        delta_direct = _solve_right_spd(torch.linalg.solve(g_block, b), h)

        # Cholesky whitening:
        #   G_B = L L^T
        #   Delta_tilde = L^T Delta
        #   B_tilde = L^{-1} B
        #   Solve row-wise: Delta_tilde * H = B_tilde
        #   Map back: Delta = L^{-T} Delta_tilde
        l = torch.linalg.cholesky(g_block)
        b_tilde = torch.linalg.solve_triangular(l, b, upper=False)
        delta_tilde = _solve_right_spd(b_tilde, h)
        delta_whiten = torch.linalg.solve_triangular(l.t(), delta_tilde, upper=True)

        max_abs = torch.max(torch.abs(delta_direct - delta_whiten)).item()
        self.assertTrue(
            torch.allclose(delta_direct, delta_whiten, atol=1e-10, rtol=1e-8),
            msg=f"direct vs whiten mismatch, max_abs={max_abs:.3e}",
        )


if __name__ == "__main__":
    unittest.main()
