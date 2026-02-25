import math
import time
import tqdm
import torch
import torch.nn as nn
import utils
import quant_utils
import logging
import adaptive_g_pairs
from prune_utils import wanda_pruning, sparseGPT_pruning, magnitude_pruning,random_pruning


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False



def _is_qk_layer(layer_key):
    if layer_key is None:
        return False
    return ('.self_attn.q_proj.' in layer_key) or ('.self_attn.k_proj.' in layer_key)


def obr_rtn_quantization(W, quantizer):
    q = quantizer.quantize(W)
    return q


def obr_gptq_quantization(W, quantizer, XTX, blocksize, W_mask, obr_alpha):
    columns = W.shape[1]
    Losses = torch.zeros_like(W)
    Q = torch.zeros_like(W)
    H = XTX
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    Hinv = H

    for i1 in range(0, columns, blocksize):
        if i1 < obr_alpha * columns:
            continue
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Losses1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]
            w = w
            q = quantizer.quantize(w.unsqueeze(1)).flatten()
            q = q * W_mask[:, col_idx]

            Q1[:, i] = q
            Losses1[:, i] = (w - q) ** 2 / d ** 2

            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        Losses[:, i1:i2] = Losses1 / 2
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    q2 = Q[:, int(0.5 * W.shape[1]):]
    return q2





class OBR_Wrapper:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0
        self.last_adaptive_stats = None


    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        self.scaler_row += torch.norm(inp.float(), p=2, dim=-1) ** 2 / self.nsamples
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())


    def baseline_with_sparsegpt_gptq_obs(self,percdamp=.01, sparsity_ratio=0.5,prune_n=0, prune_m = 0, blocksize=128,):
        # print('Baseline for Comparison with SparseGPT+GPTQ')
        W = self.layer.weight.data.clone()
        W = W.float()

        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        Losses = torch.zeros(self.rows, device=self.dev)

        try:
            H_tmp = H.clone()
            damp = percdamp * torch.mean(torch.diag(H_tmp))
            diag = torch.arange(self.columns, device=self.dev)
            H_tmp[diag, diag] += damp
            H_tmp = torch.linalg.cholesky(H_tmp)
            H_tmp = torch.cholesky_inverse(H_tmp)
            H_tmp = torch.linalg.cholesky(H_tmp, upper=True)
            Hinv = H_tmp


        except torch._C._LinAlgError:
            print("The matrix is not postive-definite, try a larger percdamp!")
            percdamp = 0.1
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(self.columns, device=self.dev)
            H[diag, diag] += damp
            H = torch.linalg.cholesky(H)
            H = torch.cholesky_inverse(H)
            H = torch.linalg.cholesky(H, upper=True)
            Hinv = H

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prune_n == 0:
                tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity_ratio)]
                mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prune_n != 0 and i % prune_m == 0:
                    tmp = W1[:, i:(i + prune_m)] ** 2 / (torch.diag(Hinv1)[i:(i + prune_m)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)

                q = w.clone()
                q[mask1[:, i]] = 0

                q = self.quantizer.quantize(q.unsqueeze(1)).flatten()

                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            W[:, i1:i2] = Q1
            Losses += torch.sum(Losses1, 1) / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        torch.cuda.synchronize()
        ##############
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        if torch.any(torch.isnan(self.layer.weight.data)):
            logging.warning('NaN in weights')
            import pprint
            pprint.pprint(self.quantizer.bits, self.quantizer.scale, self.quantizer.zero_point)
            raise ValueError('NaN in weights')



    def _apply_second_stage(self, delta_vec, I, H_II, residual_full, obr_alpha):
        partition_point = torch.searchsorted(I, int(self.columns * obr_alpha), right=False)
        idx_1 = torch.arange(0, partition_point, device=I.device)
        idx_2 = torch.arange(partition_point, I.shape[0], device=I.device)
        if idx_1.numel() == 0 or idx_2.numel() == 0:
            return delta_vec

        residual_part = residual_full[I[idx_1]]
        HII_1 = H_II[idx_2][:, idx_1]
        HII_2 = H_II[idx_2][:, idx_2]
        b2 = HII_1.matmul(residual_part)
        L2 = torch.linalg.cholesky(HII_2)
        delta_tail = torch.cholesky_solve(b2.unsqueeze(-1), L2).squeeze(-1)
        delta_vec[idx_2] += delta_tail
        return delta_vec

    def _solve_singleton_row(self, row_idx, W, W_bar, W_mask, XTX, obr_alpha):
        mask_row = W_mask[row_idx]
        I = torch.nonzero(mask_row, as_tuple=False).squeeze(1)
        Z = torch.nonzero(~mask_row.bool(), as_tuple=False).squeeze(1)
        if I.numel() == 0 or Z.numel() == 0:
            return None

        H_II = XTX[I][:, I]
        H_IZ = XTX[I][:, Z]
        W_z = W[row_idx, Z]
        b = H_IZ.matmul(W_z)
        L = torch.linalg.cholesky(H_II)
        delta_w = torch.cholesky_solve(b.unsqueeze(-1), L).squeeze(-1)

        w_prime = W_bar[row_idx, I].clone() + delta_w
        w_prime_full = W_bar[row_idx].clone()
        w_prime_full[I] = w_prime

        quantized_full = self.quantizer.quantize_one_row(w_prime_full, row_idx)
        residual_full = w_prime_full - quantized_full
        delta_w = self._apply_second_stage(delta_w, I, H_II, residual_full, obr_alpha)
        return I, delta_w

    def _stabilize_pair_block(self, g_block, eps_chol, eps_clip):
        eye = torch.eye(2, device=g_block.device, dtype=g_block.dtype)
        try:
            Lg = torch.linalg.cholesky(g_block + eps_chol * eye)
            return Lg, False, 0
        except torch._C._LinAlgError:
            eigvals, eigvecs = torch.linalg.eigh(g_block)
            eigvals = torch.clamp(eigvals, min=eps_clip)
            g_clip = eigvecs.matmul(torch.diag(eigvals)).matmul(eigvecs.t())
            Lg = torch.linalg.cholesky(g_clip + eps_chol * eye)
            return Lg, True, 1

    def _solve_pair_rows_common_only(self, row_i, row_j, pair_weight, W, W_bar, W_mask, XTX, obr_alpha, adaptive_cfg, layer_key=None):
        del pair_weight
        mask_i = W_mask[row_i].bool()
        mask_j = W_mask[row_j].bool()
        if adaptive_cfg['shared_partition'] == 'on':
            mask_pair = mask_i & mask_j
        else:
            mask_pair = mask_i | mask_j
        I = torch.nonzero(mask_pair, as_tuple=False).squeeze(1)
        Z = torch.nonzero(~mask_pair, as_tuple=False).squeeze(1)
        if I.numel() == 0 or Z.numel() == 0:
            return None, {'chol_fail_cnt': 0, 'eig_clip_cnt': 0, 'qk_common_only_pairs_cnt': 0}

        H_II = XTX[I][:, I]
        H_IZ = XTX[I][:, Z]
        try:
            L_h = torch.linalg.cholesky(H_II)
        except torch._C._LinAlgError:
            return None, {'chol_fail_cnt': 1, 'eig_clip_cnt': 0, 'qk_common_only_pairs_cnt': 0}

        b_i = H_IZ.matmul(W[row_i, Z])
        b_j = H_IZ.matmul(W[row_j, Z])
        delta_i = torch.cholesky_solve(b_i.unsqueeze(-1), L_h).squeeze(-1)
        delta_j = torch.cholesky_solve(b_j.unsqueeze(-1), L_h).squeeze(-1)
        w_prime_i = W_bar[row_i, I].clone() + delta_i
        w_prime_j = W_bar[row_j, I].clone() + delta_j

        u = 0.5 * (w_prime_i + w_prime_j)
        v = 0.5 * (w_prime_i - w_prime_j)

        w_bar_common = 0.5 * (W_bar[row_i, I] + W_bar[row_j, I])
        w_bar_common_full = 0.5 * (W_bar[row_i] + W_bar[row_j])
        delta_u = u - w_bar_common
        u_full = w_bar_common_full.clone()
        u_full[I] = u
        q_u_full = self.quantizer.quantize_one_row(u_full, row_i)
        residual_u_full = u_full - q_u_full
        delta_u = self._apply_second_stage(delta_u, I, H_II, residual_u_full, obr_alpha)
        u_refined = w_bar_common + delta_u

        u_refined_full = w_bar_common_full.clone()
        u_refined_full[I] = u_refined
        q_u_refined_full = self.quantizer.quantize_one_row(u_refined_full, row_i)
        q_u = q_u_refined_full[I]

        diff_mode = adaptive_cfg.get('qk_common_only_diff_mode', 'zero')
        if diff_mode == 'keep':
            # keep-mode deliberately preserves first-pass pair difference v;
            # only common mode u is refined/quantized.
            w_i_final = q_u + v
            w_j_final = q_u - v
        else:
            w_i_final = q_u
            w_j_final = q_u

        delta_i_final = w_i_final - W_bar[row_i, I]
        delta_j_final = w_j_final - W_bar[row_j, I]
        return {
            'I': I,
            'delta_i': delta_i_final,
            'delta_j': delta_j_final,
            'mapped_ratio': None,
            'is_qk_common_only': True,
        }, {'chol_fail_cnt': 0, 'eig_clip_cnt': 0, 'qk_common_only_pairs_cnt': 1}

    def _solve_pair_rows(self, row_i, row_j, pair_weight, W, W_bar, W_mask, XTX, obr_alpha, adaptive_cfg, layer_key=None):
        if adaptive_cfg.get('qk_common_only', False) and _is_qk_layer(layer_key):
            return self._solve_pair_rows_common_only(
                row_i, row_j, pair_weight, W, W_bar, W_mask, XTX, obr_alpha, adaptive_cfg, layer_key=layer_key
            )

        mask_i = W_mask[row_i].bool()
        mask_j = W_mask[row_j].bool()
        if adaptive_cfg['shared_partition'] == 'on':
            mask_pair = mask_i & mask_j
        else:
            mask_pair = mask_i | mask_j
        I = torch.nonzero(mask_pair, as_tuple=False).squeeze(1)
        Z = torch.nonzero(~mask_pair, as_tuple=False).squeeze(1)
        if I.numel() == 0 or Z.numel() == 0:
            return None, {'chol_fail_cnt': 0, 'eig_clip_cnt': 0, 'qk_common_only_pairs_cnt': 0}

        H_II = XTX[I][:, I]
        H_IZ = XTX[I][:, Z]
        w_pair_z = torch.stack([W[row_i, Z], W[row_j, Z]], dim=0)
        w_bar_pair_i = torch.stack([W_bar[row_i, I], W_bar[row_j, I]], dim=0)

        g_block = adaptive_g_pairs.build_stable_g_block_from_pair_weight(
            pair_weight, adaptive_cfg['eps_est']
        ).to(device=w_pair_z.device, dtype=w_pair_z.dtype)

        chol_fail_cnt = 0
        try:
            Lg, eig_clipped, chol_fail = self._stabilize_pair_block(
                g_block,
                adaptive_cfg['eps_chol'],
                adaptive_cfg['eps_clip'],
            )
            chol_fail_cnt += chol_fail
        except torch._C._LinAlgError:
            return None, {'chol_fail_cnt': 1, 'eig_clip_cnt': 1, 'qk_common_only_pairs_cnt': 0}

        # Cholesky whitening for pair block:
        #   G_B + eps I = L L^T,   \tilde{X} = L^T X,   X = L^{-T} \tilde{X}.
        Lt = Lg.t()

        # Solve pair compensation in whitened coordinates row-by-row (OBR closed form reused).
        w_tilde_z = Lt.matmul(w_pair_z)
        b_tilde = H_IZ.matmul(w_tilde_z.t())
        L_h = torch.linalg.cholesky(H_II)
        delta_tilde = torch.cholesky_solve(b_tilde, L_h).t()

        # Map compensation back to original coordinates.
        delta_pair = torch.linalg.solve_triangular(Lt, delta_tilde, upper=True)
        w_prime_pair = w_bar_pair_i + delta_pair

        # Quantize in whitened coordinates and keep error in the same whitened frame.
        w_prime_tilde = Lt.matmul(w_prime_pair)
        q_tilde_0 = self.quantizer.quantize_one_row(w_prime_tilde[0], row_i)
        q_tilde_1 = self.quantizer.quantize_one_row(w_prime_tilde[1], row_j)
        q_tilde = torch.stack([q_tilde_0, q_tilde_1], dim=0)
        residual_tilde = w_prime_tilde - q_tilde

        # Map residual back for stability guard and diagnostics.
        mapped_residual = torch.linalg.solve_triangular(Lt, residual_tilde, upper=True)

        ratio_0 = torch.norm(mapped_residual[0], p=2) / (torch.norm(W_bar[row_i, I], p=2) + 1e-12)
        ratio_1 = torch.norm(mapped_residual[1], p=2) / (torch.norm(W_bar[row_j, I], p=2) + 1e-12)
        max_ratio = max(float(ratio_0.item()), float(ratio_1.item()))
        if max_ratio > adaptive_cfg['fallback_norm_ratio']:
            return None, {'chol_fail_cnt': chol_fail_cnt, 'eig_clip_cnt': int(eig_clipped), 'mapped_ratio': max_ratio, 'qk_common_only_pairs_cnt': 0}

        # Second-stage OBR solve should also be done in whitened coordinates, then mapped back.
        delta_tilde_i = delta_tilde[0].clone()
        delta_tilde_j = delta_tilde[1].clone()
        residual_tilde_i = torch.zeros(self.columns, device=self.dev, dtype=W.dtype)
        residual_tilde_j = torch.zeros(self.columns, device=self.dev, dtype=W.dtype)
        residual_tilde_i[I] = residual_tilde[0]
        residual_tilde_j[I] = residual_tilde[1]

        delta_tilde_i = self._apply_second_stage(delta_tilde_i, I, H_II, residual_tilde_i, obr_alpha)
        delta_tilde_j = self._apply_second_stage(delta_tilde_j, I, H_II, residual_tilde_j, obr_alpha)
        delta_tilde_refined = torch.stack([delta_tilde_i, delta_tilde_j], dim=0)
        delta_pair_refined = torch.linalg.solve_triangular(Lt, delta_tilde_refined, upper=True)

        delta_i = delta_pair_refined[0]
        delta_j = delta_pair_refined[1]
        return {
            'I': I,
            'delta_i': delta_i,
            'delta_j': delta_j,
            'mapped_ratio': max_ratio,
            'is_qk_common_only': False,
        }, {'chol_fail_cnt': chol_fail_cnt, 'eig_clip_cnt': int(eig_clipped), 'qk_common_only_pairs_cnt': 0}

    def optimal_brain_restoration(self, percdamp=.01, sparsity_ratio=0.5, prune_n=0, prune_m=0, obr_rtn=False, obr_alpha=0.5, blocksize=128, adaptive_cfg=None, layer_key=None):
        W = self.layer.weight.data.clone().float()
        if not self.quantizer.ready():
            self.quantizer.find_params(W)
        XTX = self.H
        dead = torch.diag(XTX) == 0
        XTX[dead, dead] = 1
        W[:, dead] = 0
        del self.H
        damp = percdamp * torch.mean(torch.diag(XTX))
        XTX += damp * torch.eye(XTX.size(0), device=XTX.device)
        W_mask = wanda_pruning(weight=W, scaler_row=self.scaler_row, sparsity_ratio=sparsity_ratio, prune_n=prune_n, prune_m=prune_m)
        W_bar = W * W_mask
        torch.cuda.synchronize()

        Delta = torch.zeros_like(W)
        use_adaptive = adaptive_cfg is not None and adaptive_cfg.get('enabled', False) and adaptive_cfg.get('groups') is not None

        if use_adaptive:
            groups = adaptive_cfg['groups']
            pair_weights = adaptive_cfg.get('pair_weights', {})
            assigned_rows = set()
            pair_mapped_ratios = []
            fallback_pair_ids = []
            chol_fail_cnt = 0
            eig_clip_cnt = 0
            fallback_cnt = 0
            pairs_cnt = 0
            qk_common_only_pairs_cnt = 0
            singleton_solved_cnt = 0

            for pair in groups['pairs']:
                row_i, row_j = int(pair[0]), int(pair[1])
                if row_i in assigned_rows or row_j in assigned_rows:
                    continue
                pkey = (min(row_i, row_j), max(row_i, row_j))
                pair_weight = float(pair_weights.get(pkey, 0.0))
                pair_sol, pair_stats = self._solve_pair_rows(
                    row_i, row_j, pair_weight, W, W_bar, W_mask, XTX, obr_alpha, adaptive_cfg, layer_key=layer_key
                )
                chol_fail_cnt += pair_stats.get('chol_fail_cnt', 0)
                eig_clip_cnt += pair_stats.get('eig_clip_cnt', 0)
                qk_common_only_pairs_cnt += pair_stats.get('qk_common_only_pairs_cnt', 0)

                if pair_sol is None:
                    fallback_cnt += 1
                    fallback_pair_ids.append((row_i, row_j))
                    for row_idx in [row_i, row_j]:
                        row_sol = self._solve_singleton_row(row_idx, W, W_bar, W_mask, XTX, obr_alpha)
                        if row_sol is None:
                            continue
                        I, delta_w = row_sol
                        Delta[row_idx, I] = delta_w
                        assigned_rows.add(row_idx)
                        singleton_solved_cnt += 1
                    continue

                I = pair_sol['I']
                Delta[row_i, I] = pair_sol['delta_i']
                Delta[row_j, I] = pair_sol['delta_j']
                assigned_rows.add(row_i)
                assigned_rows.add(row_j)
                pairs_cnt += 1
                if pair_sol.get('mapped_ratio') is not None:
                    pair_mapped_ratios.append(pair_sol['mapped_ratio'])

            singleton_pool = set(int(x) for x in groups['singletons'])
            singleton_pool.update(set(range(self.rows)) - assigned_rows)
            for row_idx in sorted(singleton_pool):
                if row_idx in assigned_rows:
                    continue
                row_sol = self._solve_singleton_row(row_idx, W, W_bar, W_mask, XTX, obr_alpha)
                if row_sol is None:
                    continue
                I, delta_w = row_sol
                Delta[row_idx, I] = delta_w
                assigned_rows.add(row_idx)
                singleton_solved_cnt += 1

            if pair_mapped_ratios:
                ratios_t = torch.tensor(pair_mapped_ratios, device=W.device)
                max_ratio = float(ratios_t.max().item())
                p50 = float(torch.quantile(ratios_t, 0.50).item())
                p90 = float(torch.quantile(ratios_t, 0.90).item())
                p99 = float(torch.quantile(ratios_t, 0.99).item())
            else:
                max_ratio = 0.0
                p50 = 0.0
                p90 = 0.0
                p99 = 0.0

            if qk_common_only_pairs_cnt > 0:
                logging.info(
                    '[adaptive_g_pairs] layer=%s pairs_cnt=%d singletons_cnt=%d qk_common_only_pairs_cnt=%d chol_fail_cnt=%d eig_clip_cnt=%d fallback_cnt=%d mapped_ratio_qk=NA fallback_pair_ids=%s',
                    layer_key if layer_key is not None else 'unknown',
                    pairs_cnt,
                    singleton_solved_cnt,
                    qk_common_only_pairs_cnt,
                    chol_fail_cnt,
                    eig_clip_cnt,
                    fallback_cnt,
                    fallback_pair_ids[:32],
                )
            else:
                logging.info(
                    '[adaptive_g_pairs] layer=%s pairs_cnt=%d singletons_cnt=%d qk_common_only_pairs_cnt=%d chol_fail_cnt=%d eig_clip_cnt=%d fallback_cnt=%d mapped_ratio_max=%.6f mapped_ratio_p50=%.6f mapped_ratio_p90=%.6f mapped_ratio_p99=%.6f fallback_pair_ids=%s',
                    layer_key if layer_key is not None else 'unknown',
                    pairs_cnt,
                    singleton_solved_cnt,
                    qk_common_only_pairs_cnt,
                    chol_fail_cnt,
                    eig_clip_cnt,
                    fallback_cnt,
                    max_ratio,
                    p50,
                    p90,
                    p99,
                    fallback_pair_ids[:32],
                )
            self.last_adaptive_stats = {
                'pairs_cnt': int(pairs_cnt),
                'singletons_cnt': int(singleton_solved_cnt),
                'qk_common_only_pairs_cnt': int(qk_common_only_pairs_cnt),
                'chol_fail_cnt': int(chol_fail_cnt),
                'eig_clip_cnt': int(eig_clip_cnt),
                'fallback_cnt': int(fallback_cnt),
                'mapped_ratio_max': float(max_ratio),
                'mapped_ratio_p50': float(p50),
                'mapped_ratio_p90': float(p90),
                'mapped_ratio_p99': float(p99),
            }
        else:
            self.last_adaptive_stats = None
            for c in range(self.rows):
                row_sol = self._solve_singleton_row(c, W, W_bar, W_mask, XTX, obr_alpha)
                if row_sol is None:
                    continue
                I, delta_w = row_sol
                Delta[c, I] = delta_w

        W = W_bar + Delta
        torch.cuda.synchronize()
        if obr_rtn:
            q = obr_rtn_quantization(W, self.quantizer)
        else:
            q1 = self.quantizer.quantize(W[:, :int(obr_alpha * W.shape[1])])
            q2 = obr_gptq_quantization(W, self.quantizer, XTX, blocksize, W_mask, obr_alpha)
            q = torch.cat((q1, q2), dim=1)

        self.layer.weight.data = q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        if torch.any(torch.isnan(self.layer.weight.data)):
            logging.warning('NaN in weights')
            import pprint
            pprint.pprint(self.quantizer.bits, self.quantizer.scale, self.quantizer.zero_point)
            raise ValueError('NaN in weights')


    def free(self):
        self.H = None
        self.Losses = None
        self.Trace = None
        torch.cuda.empty_cache()
        utils.cleanup_memory(verbos=False)


        
@torch.no_grad()
def obr_fwrd(model, dataloader, dev, args):
    logging.info('-----Join Quantization & Sparsification Start!-----\n')
    adaptive_runtime = None
    if args.adaptive_g_pairs:
        adaptive_runtime = adaptive_g_pairs.AdaptiveGPairsRuntime(args)
    qk_common_only_total_pairs = 0
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb = model.model.rotary_emb.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    quantizers = {}
    sequential = [
                ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
                ['self_attn.o_proj.module'],
                ['mlp.up_proj.module', 'mlp.gate_proj.module'],
                ['mlp.down_proj.module']
            ]
    for i in range(len(layers)):
        print(f'\nLayer {i}:', flush=True, end=' ')
        layer = layers[i].to(dev)
        full = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])
        for names in sequential:
            subset = {n: full[n] for n in names}

            gptq = {}
            for name in subset:
                print(f'{name}', end='  ', flush=True)
                layer_weight_bits = args.w_bits
                layer_weight_sym = not(args.w_asym)
                if 'lm_head' in name:
                    layer_weight_bits = 16
                    continue
                if args.int8_down_proj and 'down_proj' in name:
                    layer_weight_bits = 8
                gptq[name] = OBR_Wrapper(subset[name])
                gptq[name].quantizer = quant_utils.WeightQuantizer()
                gptq[name].quantizer.configure(
                    layer_weight_bits, perchannel=True, sym=layer_weight_sym, mse=args.w_clip
                )

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data, out.data)
                return tmp
            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
            for h in handles:
                h.remove()

            for name in subset:
                # gptq[name].baseline_with_sparsegpt_gptq_obs(percdamp=args.percdamp, sparsity_ratio=args.sparsity_ratio, prune_n=args.prune_n, prune_m = args.prune_m)
                adaptive_cfg = None
                layer_key = 'model.layers.%d.%s' % (i, name)
                if adaptive_runtime is not None:
                    groups_entry = adaptive_runtime.resolve_layer_groups(layer_key, subset[name].weight.data)
                    if groups_entry is not None:
                        adaptive_cfg = {
                            'enabled': True,
                            'groups': groups_entry,
                            'pair_weights': adaptive_g_pairs.extract_pair_weights(groups_entry),
                            'eps_est': args.adaptive_g_eps_est,
                            'eps_chol': args.adaptive_g_eps_chol,
                            'eps_clip': args.adaptive_g_eps_clip,
                            'fallback_norm_ratio': args.adaptive_g_fallback_norm_ratio,
                            'shared_partition': args.adaptive_g_shared_partition,
                            'qk_common_only': bool(args.adaptive_g_qk_common_only),
                            'qk_common_only_diff_mode': args.adaptive_g_qk_common_only_diff_mode,
                        }
                gptq[name].optimal_brain_restoration(percdamp=args.percdamp,
                                                     sparsity_ratio=args.sparsity_ratio,
                                                     prune_n=args.prune_n, prune_m = args.prune_m,
                                                     obr_alpha=args.obr_alpha,
                                                     obr_rtn=args.obr_rtn,
                                                     adaptive_cfg=adaptive_cfg,
                                                     layer_key=layer_key)
                quantizers['model.layers.%d.%s' % (i, name)] = gptq[name].quantizer
                if adaptive_cfg is not None and gptq[name].last_adaptive_stats is not None:
                    qk_common_only_total_pairs += int(gptq[name].last_adaptive_stats.get('qk_common_only_pairs_cnt', 0))
                gptq[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        layers[i] = layer.cpu()
        del layer
        del gptq 
        torch.cuda.empty_cache()

        inps, outs = outs, inps
        #break


    model.config.use_cache = use_cache
    if adaptive_runtime is not None:
        adaptive_runtime.maybe_save_generated()
    if bool(args.adaptive_g_qk_common_only):
        logging.info(
            '[adaptive_g_pairs] qk_common_only_total_pairs=%d qk_common_only_diff_mode=%s',
            qk_common_only_total_pairs,
            args.adaptive_g_qk_common_only_diff_mode,
        )
    utils.cleanup_memory(verbos=True)
    logging.info('-----Join Quantization & Sparsification Done!-----\n')
    return quantizers
