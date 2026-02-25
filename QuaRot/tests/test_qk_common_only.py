import unittest

import torch

from obr_utils import OBR_Wrapper


class _DummyQuantizer:
    def quantize_one_row(self, x, _row_idx):
        return x

    def ready(self):
        return True


class TestQKCommonOnly(unittest.TestCase):
    def _make_wrapper(self):
        layer = torch.nn.Linear(6, 4, bias=False)
        wrapper = OBR_Wrapper(layer)
        wrapper.quantizer = _DummyQuantizer()
        return wrapper

    def _make_inputs(self):
        torch.manual_seed(0)
        w = torch.randn(4, 6)
        w_bar = w.clone()
        w_mask = torch.tensor(
            [
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 0, 1, 0, 1, 0],
                [1, 0, 0, 1, 0, 1],
            ],
            dtype=torch.bool,
        )
        a = torch.randn(6, 6)
        xtx = a @ a.t() + 0.1 * torch.eye(6)
        return w, w_bar, w_mask, xtx

    def test_common_only_zero_mode_skips_cholesky_and_ties_rows(self):
        wrapper = self._make_wrapper()
        w, w_bar, w_mask, xtx = self._make_inputs()

        def _fail(*_args, **_kwargs):
            raise AssertionError("_stabilize_pair_block should not be called in qk common-only")

        wrapper._stabilize_pair_block = _fail
        cfg = {
            "shared_partition": "off",
            "qk_common_only": True,
            "qk_common_only_diff_mode": "zero",
            "fallback_norm_ratio": 3.0,
        }
        sol, stats = wrapper._solve_pair_rows(
            0, 1, 0.99, w, w_bar, w_mask, xtx, 0.5, cfg, layer_key="model.layers.0.self_attn.q_proj.module"
        )
        self.assertIsNotNone(sol)
        self.assertEqual(stats.get("qk_common_only_pairs_cnt"), 1)

        i = sol["I"]
        wi = w_bar[0, i] + sol["delta_i"]
        wj = w_bar[1, i] + sol["delta_j"]
        self.assertTrue(torch.allclose(wi, wj, atol=1e-6, rtol=1e-6))

    def test_common_only_keep_mode_preserves_diff(self):
        wrapper = self._make_wrapper()
        w, w_bar, w_mask, xtx = self._make_inputs()
        w[0, :] += 0.5
        w[1, :] -= 0.25

        cfg = {
            "shared_partition": "off",
            "qk_common_only": True,
            "qk_common_only_diff_mode": "keep",
            "fallback_norm_ratio": 3.0,
        }
        sol, stats = wrapper._solve_pair_rows(
            0, 1, 0.99, w, w_bar, w_mask, xtx, 0.5, cfg, layer_key="model.layers.0.self_attn.k_proj.module"
        )
        self.assertIsNotNone(sol)
        self.assertEqual(stats.get("qk_common_only_pairs_cnt"), 1)
        i = sol["I"]
        wi = w_bar[0, i] + sol["delta_i"]
        wj = w_bar[1, i] + sol["delta_j"]
        self.assertGreater(torch.norm(wi - wj, p=2).item(), 1e-6)

    def test_non_qk_layer_does_not_use_common_only_branch(self):
        wrapper = self._make_wrapper()
        w, w_bar, w_mask, xtx = self._make_inputs()
        calls = {"n": 0}

        def _count(*_args, **_kwargs):
            calls["n"] += 1
            eye = torch.eye(2, dtype=w.dtype)
            return eye, False, 0

        wrapper._stabilize_pair_block = _count
        cfg = {
            "shared_partition": "off",
            "qk_common_only": True,
            "qk_common_only_diff_mode": "zero",
            "fallback_norm_ratio": 1e9,
            "eps_est": 1e-4,
            "eps_chol": 1e-4,
            "eps_clip": 1e-4,
        }
        _sol, _stats = wrapper._solve_pair_rows(
            0, 1, 0.99, w, w_bar, w_mask, xtx, 0.5, cfg, layer_key="model.layers.0.self_attn.v_proj.module"
        )
        self.assertGreater(calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
