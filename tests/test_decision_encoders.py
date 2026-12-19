import tempfile
import unittest
from pathlib import Path

import torch
from minimind.model.model_minimind import MiniMindConfig

from decrl.model.decision_batch import prepare_decision_batch
from decrl.model.decision_schema import DecisionRequest, Option, Question
from decrl.model.model_decision import ENCODERS, DecisionModel
from decrl.utils import load_tokenizer


class DecisionEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()
        cls.cfg = MiniMindConfig(hidden_size=32, num_hidden_layers=2, max_position_embeddings=256)
        cls.options = [Option("n", "north"), Option("w", "go west"), Option("e", "east")]
        cls.requests = [
            DecisionRequest(
                "short",
                {
                    "n": Question("noul", "Will we win?"),
                    "m": Question("choice", "Go where?", cls.options),
                    "s": Question("score", "How safe?", [Option("a", "low", 0), Option("b", "high", 1)]),
                },
            ),
            DecisionRequest(
                "a considerably longer state", {"m": Question("choice", "Go where?", cls.options[:2])}
            ),
        ]
        cls.batch, _ = prepare_decision_batch(cls.requests, cls.tok)

    def test_mask_alignment_and_candidate_permutation(self):
        single, _ = prepare_decision_batch(self.requests[:1], self.tok)
        reverse, _ = prepare_decision_batch(
            [DecisionRequest("short", {"m": Question("choice", "Go where?", self.options[::-1])})], self.tok
        )
        noul, _ = prepare_decision_batch(
            [DecisionRequest("short", {"n": self.requests[0].questions["n"]})], self.tok
        )
        for encoder in ENCODERS:
            with self.subTest(encoder=encoder):
                model = DecisionModel(self.cfg, encoder=encoder).eval()
                out = model(**self.batch)
                self.assertTrue(torch.isneginf(out["choice"]["logits"][1, 2]))
                self.assertEqual(out["choice"]["question_indices"], [1, 3])
                one = model(**single)
                for kind in out:
                    torch.testing.assert_close(out[kind]["logits"][0], one[kind]["logits"][0])
                torch.testing.assert_close(model(**noul)["noul"]["logits"], one["noul"]["logits"])
                torch.testing.assert_close(model(**reverse)["choice"]["logits"].flip(1), one["choice"]["logits"])

    def test_joint_cache_matches_unpadded_concatenation(self):
        model = DecisionModel(self.cfg, encoder="joint").eval()
        out = model(**self.batch)
        for i, request in enumerate(self.requests):
            s = self.tok.encode(request.state)
            q = self.tok.encode(request.questions["m"].text)
            for j, option in enumerate(request.questions["m"].options):
                eos = [self.cfg.eos_token_id]
                full = torch.tensor([s + eos + q + eos + self.tok.encode(option.text)])
                h, _, _ = model.backbone(full)
                fused = model.fusion(torch.cat([h[:, len(s) - 1], h[:, len(s) + len(q)]], -1))
                expected = model.choice_head(torch.cat([fused, h[:, -1]], -1))
                torch.testing.assert_close(out["choice"]["logits"][i, j], expected.squeeze())

    def test_gradients_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "weights.pth"
            for encoder in ENCODERS:
                for lora in (False, True):
                    with self.subTest(encoder=encoder, lora=lora):
                        model = DecisionModel(self.cfg, encoder=encoder)
                        if lora:
                            model.enable_lora()
                        model.train()
                        output = model(**self.batch)
                        sum(
                            h["logits"].masked_fill(~torch.isfinite(h["logits"]), 0).sum() for h in output.values()
                        ).backward()
                        for name, p in model.named_parameters():
                            if name.startswith("backbone.") and not name.endswith((".a.weight", ".b.weight")):
                                self.assertIsNone(p.grad, name)
                            else:
                                self.assertIsNotNone(p.grad, name)
                                self.assertTrue(torch.isfinite(p.grad).all(), name)
                                if name.endswith(".b.weight"):
                                    self.assertGreater(p.grad.norm().item(), 0)
                        model.eval()
                        saved = model.checkpoint(observation_format="compact", max_length=512)
                        if encoder == "last" and not lora:
                            saved = model.state_dict()
                        torch.save(saved, path)
                        loaded, _ = DecisionModel.from_checkpoint(path, self.cfg)
                        expected = model(**self.batch)
                        actual = loaded.eval()(**self.batch)
                        for kind in actual:
                            torch.testing.assert_close(actual[kind]["logits"], expected[kind]["logits"])

    def test_lora_training_updates_only_adapters_in_backbone(self):
        model = DecisionModel(self.cfg, encoder="joint").eval()
        original = model(**self.batch)["choice"]["logits"]
        model.enable_lora(rank=4)
        torch.testing.assert_close(original, model(**self.batch)["choice"]["logits"])
        proj = model.backbone.layers[0].self_attn.q_proj
        frozen = proj.base.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model.train()
        self.assertFalse(model.backbone.training)
        self.assertTrue(proj.dropout.training)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            model(**self.batch)["choice"]["logits"][:, 0].sum().backward()
            optimizer.step()
        self.assertGreater(proj.a.weight.grad.norm().item(), 0)
        self.assertGreater(proj.b.weight.norm().item(), 0)
        torch.testing.assert_close(frozen, proj.base.weight, atol=0, rtol=0)
        model.eval()
        self.assertFalse(proj.dropout.training)

    def test_empty_state_rejected(self):
        for encoder in ENCODERS:
            with self.subTest(encoder=encoder):
                empty = torch.zeros_like(self.batch["state_attention_mask"])
                with self.assertRaisesRegex(ValueError, "zero length"):
                    DecisionModel(self.cfg, encoder=encoder)(**dict(self.batch, state_attention_mask=empty))

    def test_joint_position_limit_includes_suffix(self):
        cfg = MiniMindConfig(
            hidden_size=32, num_hidden_layers=1, max_position_embeddings=self.batch["state_ids"].size(1)
        )
        with self.assertRaisesRegex(ValueError, "position limit"):
            DecisionModel(cfg, encoder="joint")(**self.batch)
