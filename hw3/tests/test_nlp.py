"""Проверки численной корректности и контрактов NLP-варианта без скачиваний.

Запуск: python -m unittest discover -s tests -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import RandomSampler, SequentialSampler

from modules.attention import scaled_dot_product_attention
from modules.embeddings import LearnablePositionalEmbedding, collate_fn, sinusoidal_positional_encoding
from modules.text_classifier import TextClassifier, masked_mean_pooling
from scripts import train_text as training


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(20, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class FakeSplit:
    def __init__(self, size):
        self.rows = [{"text": str(i), "id": str(i), "label": "alarm"} for i in range(size)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, name):
        return [row[name] for row in self.rows]

    def shuffle(self, seed):
        return self

    def select(self, indices):
        subset = FakeSplit(0)
        subset.rows = [self.rows[i] for i in indices]
        return subset


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, texts, truncation, max_length):
        return {"input_ids": [[2, 3, 4][:max_length] for _ in texts]}


class NLPTests(unittest.TestCase):
    def test_collate_lengths_not_token_values(self):
        ids, mask = collate_fn([[2, 0, 3], [4], []], pad_id=0)
        self.assertEqual(ids.tolist(), [[2, 0, 3], [4, 0, 0], [0, 0, 0]])
        self.assertEqual(mask.tolist(), [[True, True, True], [True, False, False], [False]*3])
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(mask.dtype, torch.bool)
        with self.assertRaises(ValueError):
            collate_fn([])

    def test_positions_odd_dimension(self):
        pe = sinusoidal_positional_encoding(4, 7)
        self.assertEqual(pe.shape, (4, 7))
        self.assertFalse(pe.requires_grad)
        with self.assertRaises(ValueError):
            LearnablePositionalEmbedding(4, 7)(torch.zeros(1, 5, 7))

    def test_attention_matches_pytorch_and_masks_gradients(self):
        torch.manual_seed(0)
        q = torch.randn(2, 3, 4, 8, requires_grad=True)
        k = torch.randn(2, 3, 5, 8, requires_grad=True)
        v = torch.randn(2, 3, 5, 6, requires_grad=True)
        mask = torch.tensor([[[[True, True, False, False, False]]], [[[False]*5]]])
        output, weights = scaled_dot_product_attention(q, k, v, mask)
        expected = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.testing.assert_close(output, expected)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(weights[1].count_nonzero().item(), 0)
        output.sum().backward()
        self.assertEqual(k.grad[:, :, 2:].count_nonzero().item(), 0)
        self.assertEqual(v.grad[:, :, 2:].count_nonzero().item(), 0)

    def test_pooling_values_empty_rows_and_gradients(self):
        hidden = torch.tensor([[[1.], [3.], [99.]], [[8.], [9.], [10.]]], requires_grad=True)
        mask = torch.tensor([[True, True, False], [False, False, False]])
        output = masked_mean_pooling(hidden, mask)
        torch.testing.assert_close(output, torch.tensor([[2.], [0.]]))
        output.sum().backward()
        torch.testing.assert_close(hidden.grad[0, :, 0], torch.tensor([.5, .5, 0.]))
        for bad_hidden, bad_mask in [(hidden[0], mask), (hidden, mask[:1]), (hidden, mask[:, :1])]:
            with self.assertRaises(ValueError):
                masked_mean_pooling(bad_hidden, bad_mask)

    def test_real_encoder_padding_invariance_and_backprop(self):
        for pooling in ("mean", "cls"):
            model = TextClassifier(30, 3, d_model=8, num_heads=2, d_ff=16, pooling=pooling).eval()
            short = torch.tensor([[2, 3, 4]])
            padded = torch.tensor([[2, 3, 4, 0, 0]])
            torch.testing.assert_close(model(short), model(padded), atol=1e-6, rtol=1e-5)
            logits = model(torch.zeros(2, 3, dtype=torch.long))
            self.assertTrue(torch.isfinite(logits).all())
            model(short).sum().backward()
            self.assertIsNotNone(model.encoder.embedding.token_embedding.weight.grad)
            encoder_params = sum(p.numel() for p in model.encoder.parameters())
            self.assertEqual(sum(p.numel() for p in model.parameters()), encoder_params + 8*3 + 3)
        with self.assertRaises(ValueError):
            TextClassifier(30, 3, pooling="bad")

    def test_batch_and_loaders(self):
        batch = training.batch_collate([([2, 3, 4], 0), ([2, 4], 17)], 0)
        self.assertEqual(batch["labels"].tolist(), [0, 17])
        self.assertEqual(batch["labels"].dtype, torch.long)
        self.assertEqual(batch["attention_mask"].tolist(), [[True]*3, [True, True, False]])
        fake = {name: FakeSplit(700) for name in ("train", "validation", "test")}
        with patch.object(training, "load_dataset", return_value=fake):
            train, val, test = training.get_dataloaders(FakeTokenizer(), num_workers=0, fast=True)
        self.assertEqual([len(x.dataset) for x in (train, val, test)], [512, 256, 256])
        self.assertIsInstance(train.sampler, RandomSampler)
        self.assertIsInstance(test.sampler, SequentialSampler)
        self.assertTrue(train.drop_last)
        self.assertFalse(val.drop_last)
        self.assertFalse(test.drop_last)

    def test_freezing_training_and_reproducibility(self):
        with patch.object(training.AutoModel, "from_pretrained", side_effect=lambda _: TinyBackbone()):
            model = training.get_pretrained_encoder(2)
            full = training.get_pretrained_encoder(2, freeze_backbone=False)
        self.assertTrue(all(p.requires_grad == name.startswith("head.") for name, p in model.named_parameters()))
        self.assertTrue(all(p.requires_grad for p in full.parameters()))
        initial = {name: p.detach().clone() for name, p in model.state_dict().items()}
        batch = {"input_ids": torch.tensor([[2, 3], [4, 5], [2, 3], [4, 5]]),
                 "attention_mask": torch.ones(4, 2, dtype=torch.bool),
                 "labels": torch.tensor([0, 1, 0, 1])}
        history = training.train(model, [batch]*5, [batch], epochs=4, lr=.1, device="cpu")
        self.assertEqual(set(history), {"train_loss", "val_loss", "val_acc"})
        self.assertTrue(all(len(values) == 4 for values in history.values()))
        self.assertLess(history["train_loss"][-1], history["train_loss"][0])
        torch.testing.assert_close(model.backbone.embedding.weight, initial["backbone.embedding.weight"])
        model.load_state_dict(initial)
        repeated = training.train(model, [batch]*5, [batch], epochs=4, lr=.1, device="cpu")
        self.assertEqual(history, repeated)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
