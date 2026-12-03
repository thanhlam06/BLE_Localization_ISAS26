import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch

from src.data.tuple_cap8 import apply_tuple_cap8
from src.losses.sce_loss import FlexibleLocLoss
from src.models.dual_scale_gru import DualScaleCausalLocNet, OfflineBiGRUCommittee
from src.models.rcl_net import RobustCausalLocNet
from src.models.uji_mlp import CompactFingerprintMLP
from src.postproc.causal_hmm import apply_causal_forward_filter, estimate_transition_matrix
from src.postproc.causal_hsmm import fit_hsmm_parameters, run_online_causal_hsmm
from src.postproc.openset import compute_openset_metrics


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRCLNetV2Pipeline(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

    def test_configs_valid_schema(self) -> None:
        for cfg_name in ("isas2026.json", "sphere.json", "ujiindoorloc.json"):
            cfg_path = REPO_ROOT / "configs" / cfg_name
            self.assertTrue(cfg_path.is_file(), f"Missing config {cfg_name}")
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)
            self.assertGreater(len(data), 0)

    def test_models_forward_param_budget_and_logit_clip(self) -> None:
        x23 = torch.randn(4, 10, 23)
        m_v1 = RobustCausalLocNet(input_dim=23, num_classes=21, logit_clip_M=10.0)
        z_v1 = m_v1(x23)
        self.assertEqual(tuple(z_v1.shape), (4, 21))
        self.assertLess(m_v1.count_parameters(), 350_000)
        self.assertLessEqual(float(z_v1.detach().abs().max()), 10.0 + 1e-5)

        x46 = torch.randn(4, 10, 46)
        m_v2 = DualScaleCausalLocNet(input_dim=46, num_classes=21, logit_clip_M=10.0, use_drift_dropout=True)
        m_v2.eval()
        z_v2 = m_v2(x46)
        self.assertEqual(tuple(z_v2.shape), (4, 21))
        self.assertLess(m_v2.count_parameters(), m_v1.count_parameters())
        self.assertLessEqual(float(z_v2.detach().abs().max()), 10.0 + 1e-5)

        m_oof = OfflineBiGRUCommittee(input_dim=46, num_classes=21)
        self.assertEqual(tuple(m_oof(x46).shape), (4, 21))

        m_uji = CompactFingerprintMLP(input_dim=1040, num_classes=13, logit_clip_M=10.0)
        z_uji = m_uji(torch.randn(4, 1040))
        self.assertEqual(tuple(z_uji.shape), (4, 13))
        self.assertLessEqual(float(z_uji.detach().abs().max()), 10.0 + 1e-5)

    def test_flexible_loc_loss_modes_and_backward(self) -> None:
        logits = torch.randn(8, 5, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.long)
        cw = torch.tensor([1.0, 2.0, 1.5, 0.8, 3.0], dtype=torch.float32)
        sw = torch.linspace(0.5, 1.5, steps=8)

        for use_cw, use_rce in ((False, False), (True, False), (True, True)):
            loss_fn = FlexibleLocLoss(
                num_classes=5,
                use_class_weights=use_cw,
                use_rce=use_rce,
                class_weights=cw,
            )
            loss = loss_fn(logits, targets, sample_weights=sw)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(logits.grad)
            logits.grad.zero_()

    def test_tuple_cap8_deduplication(self) -> None:
        rows = [
            {
                "timestamp": f"2023-04-10 10:00:00.{i:03d}",
                "timestamp_second": "2023-04-10 10:00:00",
                "mac_address": "B01",
                "room": "501",
                "rssi": -70 - i,
            }
            for i in range(20)
        ] + [
            {
                "timestamp": f"2023-04-10 10:00:01.{i:03d}",
                "timestamp_second": "2023-04-10 10:00:01",
                "mac_address": "B02",
                "room": "501",
                "rssi": -65 - i,
            }
            for i in range(5)
        ]
        df = pd.DataFrame(rows)
        capped = apply_tuple_cap8(df, max_cap=8)
        counts = capped.groupby(["timestamp_second", "mac_address", "room"]).size()
        self.assertEqual(int(counts.max()), 8)
        self.assertEqual(len(capped), 8 + 5)

    def test_hmm_and_hsmm_strict_causality_and_gap_reset(self) -> None:
        num_classes = 4
        y_tr = np.array([0] * 12 + [1] * 8 + [2] * 15 + [3] * 6 + [0] * 10, dtype=np.int64)
        grp_tr = np.zeros_like(y_tr)
        ts_tr = np.arange(len(y_tr), dtype=np.int64)

        T_mat = estimate_transition_matrix(y_tr, grp_tr, ts_tr, num_classes=num_classes)
        self.assertTrue(np.allclose(T_mat.sum(axis=1), 1.0))

        hsmm = fit_hsmm_parameters(y_tr, grp_tr, ts_tr, num_classes=num_classes, d_max=30)
        self.assertTrue(np.allclose(np.diag(hsmm["A"]), 0.0))
        self.assertTrue(np.allclose(hsmm["A"].sum(axis=1), 1.0))

        logits = np.random.randn(20, num_classes)
        ts_te = np.arange(20, dtype=np.int64)
        ts_te[12:] += 30  # Force a >5s gap reset at t=12

        # Perturb future frames after t=8; strictly causal filters MUST match identically on [0..8]
        logits_future_mod = logits.copy()
        logits_future_mod[9:] += 15.0

        p_hmm_a = apply_causal_forward_filter(logits, ts_te, T_mat, gamma=0.5, temperature=2.0)
        p_hmm_b = apply_causal_forward_filter(logits_future_mod, ts_te, T_mat, gamma=0.5, temperature=2.0)
        self.assertTrue(np.allclose(p_hmm_a[:9], p_hmm_b[:9], atol=1e-12))
        self.assertTrue(np.allclose(p_hmm_a.sum(axis=1), 1.0))

        p_hsmm_a = run_online_causal_hsmm(logits, ts_te, hsmm, T_cal=2.0, eta=0.5)
        p_hsmm_b = run_online_causal_hsmm(logits_future_mod, ts_te, hsmm, T_cal=2.0, eta=0.5)
        self.assertTrue(np.allclose(p_hsmm_a[:9], p_hsmm_b[:9], atol=1e-12))
        self.assertTrue(np.allclose(p_hsmm_a.sum(axis=1), 1.0))

    def test_openset_energy_and_entropy_metrics(self) -> None:
        in_dist = np.tile(np.array([9.0, -3.0, -3.0, -3.0]), (40, 1)) + np.random.randn(40, 4) * 0.2
        ood = np.zeros((20, 4)) + np.random.randn(20, 4) * 0.2
        logits = np.vstack([in_dist, ood])
        is_ood = np.array([False] * 40 + [True] * 20)

        metrics = compute_openset_metrics(logits, is_ood, temperature=1.0)
        self.assertGreater(metrics["energy_auroc"], 0.99)
        self.assertGreater(metrics["entropy_auroc"], 0.99)
        self.assertLessEqual(metrics["energy_fpr95"], 0.05)


if __name__ == "__main__":
    unittest.main()
