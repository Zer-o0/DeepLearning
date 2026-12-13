"""Проверки разделов 1–3 по найденному условию docs/homework.md."""

import math
import unittest
from unittest.mock import patch

import torch
from torch import nn

from modules.attention import MultiHeadAttention
from modules.embeddings import (
    LearnablePositionalEmbedding, TokenEmbeddingPipeline,
    collate_fn, sinusoidal_positional_encoding,
)
from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.transformer import TransformerEncoder, TransformerEncoderBlock


class TokenizationTests(unittest.TestCase):
    def test_bpe_roundtrip_oov_copy_and_refit(self):
        tok = BPETokenizer()
        with self.assertRaises(RuntimeError):
            tok.encode("hello")
        with self.assertRaises(RuntimeError):
            tok.decode([])
        with self.assertRaises(ValueError):
            tok.fit(["hello"], 0)
        texts = ["low lower lowest", "newer wider", "low low", "hello world"]
        for size in (1, 25, 1000):
            tok.fit(texts, size)
            for text in texts + [" low   lower \t", "", "  "]:
                self.assertEqual(tok.decode(tok.encode(text)), " ".join(text.split()))
            copy = tok.vocab
            copy["invented"] = -1
            self.assertNotIn("invented", tok.vocab)
        with self.assertRaises(KeyError):
            tok.encode("Z")
        with self.assertRaises(KeyError):
            tok.decode([-1])
        tok.fit(["xx xx"], 8)
        self.assertEqual(tok.decode(tok.encode("xx")), "xx")
        with self.assertRaises(KeyError):
            tok.encode("low")

    def test_bpe_frequency_merge_and_determinism(self):
        tok = BPETokenizer()
        tok.fit(["aa aa ab"], 4)
        self.assertEqual(tok._merges, [("a", "a</w>")])
        self.assertEqual(tok.encode("aa"), [tok.vocab["aa</w>"]])
        other = BPETokenizer()
        other.fit(["aa aa ab"], 4)
        self.assertEqual(tok.vocab, other.vocab)
        empty = BPETokenizer()
        empty.fit([], 10)
        self.assertEqual(empty.encode(""), [])
        self.assertEqual(empty.decode([]), "")

    def test_smiles_tokens_specials_and_unknowns(self):
        tok = SmilesTokenizer()
        with self.assertRaises(RuntimeError):
            tok.encode("CC")
        with self.assertRaises(RuntimeError):
            tok.decode([])
        self.assertEqual(tok.tokenize("BrC[C@@H](Cl)[nH]C%12"),
                         ["Br", "C", "[C@@H]", "(", "Cl", ")", "[nH]", "C", "%", "1", "2"])
        corpus = ["CC(=O)[O-]", "BrCCl", "c1cc[nH]c1", "N[C@@H](C)C(=O)O", "C/C=C\\C"]
        tok.fit(corpus)
        self.assertEqual([tok.vocab[t] for t in tok.SPECIAL_TOKENS], list(range(4)))
        self.assertEqual(list(tok.vocab)[4:], sorted(set(t for s in corpus for t in tok.tokenize(s))))
        for smiles in corpus:
            ids = tok.encode(smiles)
            self.assertEqual((ids[0], ids[-1]), (2, 3))
            self.assertEqual(tok.decode(ids), smiles)
            self.assertEqual(tok.decode(tok.encode(smiles, False)), smiles)
        self.assertEqual(tok.encode("Z", False), [1])
        self.assertEqual(tok.decode([2, 1, 999, 3]), "")
        self.assertEqual(tok.decode([2, 1, 999, 3], False), "<bos><unk><eos>")
        copied = tok.vocab
        copied.clear()
        self.assertGreater(tok.vocab_size, 4)
        tok.fit([])
        self.assertEqual(tok.vocab_size, 4)


class EmbeddingTests(unittest.TestCase):
    def test_sinusoidal_formula_all_dimensions(self):
        for dimension in (1, 2, 7, 8):
            actual = sinusoidal_positional_encoding(5, dimension)
            expected = torch.tensor([
                [math.sin(p / 10000 ** (2*(i//2)/dimension)) if i % 2 == 0
                 else math.cos(p / 10000 ** (2*(i//2)/dimension))
                 for i in range(dimension)] for p in range(5)
            ])
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual.dtype, torch.float32)
        for length, dimension in [(0, 3), (3, 0), (-1, 3)]:
            with self.assertRaises(ValueError):
                sinusoidal_positional_encoding(length, dimension)
            with self.assertRaises(ValueError):
                LearnablePositionalEmbedding(length, dimension)

    def test_learnable_positions_shared_across_batch_and_gradients(self):
        model = LearnablePositionalEmbedding(6, 5)
        x = torch.zeros(2, 4, 5, requires_grad=True)
        output = model(x)
        torch.testing.assert_close(output[0], output[1])
        output.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 7, 5))

    def test_pipeline_scale_norm_buffer_and_padding_gradient(self):
        ids = torch.tensor([[2, 3, 0]])
        for kind in ("sinusoidal", "learnable"):
            model = TokenEmbeddingPipeline(10, 4, 6, pos_encoding=kind, dropout=0, layer_norm=False)
            base = model.token_embedding(ids) * 2
            if kind == "sinusoidal":
                expected = base + sinusoidal_positional_encoding(6, 4)[:3]
                self.assertNotIn("pe", model.state_dict())
                self.assertIn("pe", dict(model.named_buffers()))
            else:
                expected = model.positional_embedding(base)
            torch.testing.assert_close(model(ids), expected)
            model(ids).sum().backward()
            self.assertEqual(model.token_embedding.weight.grad[0].count_nonzero().item(), 0)
            self.assertGreater(model.token_embedding.weight.grad[2].abs().sum().item(), 0)
            with self.assertRaises(ValueError):
                model(torch.zeros(1, 7, dtype=torch.long))
        with self.assertRaises(ValueError):
            TokenEmbeddingPipeline(10, 4, 6, pos_encoding="bad")
        model = TokenEmbeddingPipeline(10, 4, 6, dropout=0)
        expected = nn.functional.layer_norm(
            model.token_embedding(ids)*2 + model.pe[:3], (4,), model.norm.weight, model.norm.bias
        )
        torch.testing.assert_close(model(ids), expected)
        padded, mask = collate_fn([[], []], pad_id=9)
        self.assertEqual(padded.shape, (2, 0))
        self.assertEqual(mask.shape, (2, 0))


class TransformerTests(unittest.TestCase):
    def test_cross_attention_matches_pytorch(self):
        torch.manual_seed(12)
        model = MultiHeadAttention(12, 3)
        reference = nn.MultiheadAttention(12, 3, dropout=0, batch_first=True)
        with torch.no_grad():
            reference.in_proj_weight.copy_(torch.cat([model.w_q.weight, model.w_k.weight, model.w_v.weight]))
            reference.in_proj_bias.copy_(torch.cat([model.w_q.bias, model.w_k.bias, model.w_v.bias]))
            reference.out_proj.load_state_dict(model.w_o.state_dict())
        q = torch.randn(2, 4, 12, requires_grad=True)
        k = torch.randn(2, 6, 12, requires_grad=True)
        v = torch.randn(2, 6, 12, requires_grad=True)
        mask = torch.tensor([[[True, True, True, False, False, False]], [[True]*6]])
        expected, _ = reference(q, k, v, key_padding_mask=~mask.squeeze(1), need_weights=False)
        actual = model(q, k, v, mask)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4*12*12 + 4*12)
        actual.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        for args in [(10, 3), (8, 0)]:
            with self.assertRaises(ValueError):
                MultiHeadAttention(*args)

    def test_pre_norm_block_matches_pytorch_and_residual(self):
        torch.manual_seed(13)
        model = TransformerEncoderBlock(8, 2, 17, dropout=0).eval()
        reference = nn.TransformerEncoderLayer(8, 2, 17, dropout=0, activation="gelu", batch_first=True, norm_first=True).eval()
        with torch.no_grad():
            reference.self_attn.in_proj_weight.copy_(torch.cat([model.self_attn.w_q.weight, model.self_attn.w_k.weight, model.self_attn.w_v.weight]))
            reference.self_attn.in_proj_bias.copy_(torch.cat([model.self_attn.w_q.bias, model.self_attn.w_k.bias, model.self_attn.w_v.bias]))
            reference.self_attn.out_proj.load_state_dict(model.self_attn.w_o.state_dict())
            for name in ("norm1", "norm2", "linear1", "linear2"):
                getattr(reference, name).load_state_dict(getattr(model, name).state_dict())
        x = torch.randn(2, 5, 8, requires_grad=True)
        mask = torch.tensor([[[True]*3 + [False]*2], [[True]*5]])
        expected = reference(x, src_key_padding_mask=~mask.squeeze(1))
        torch.testing.assert_close(model(x, mask), expected, atol=1e-6, rtol=1e-5)
        model(x, mask).square().sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertEqual(sum(isinstance(m, nn.Dropout) for m in model.modules()), 3)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        torch.testing.assert_close(model(x, mask), x)

    def test_encoder_mask_contract_and_names(self):
        for n in (0, 1, 3):
            model = TransformerEncoder(30, 8, 2, 16, n, 12, dropout=0).eval()
            self.assertIsInstance(model.embedding, TokenEmbeddingPipeline)
            self.assertIsInstance(model.final_norm, nn.LayerNorm)
            self.assertEqual(len(model.layers), n)
            ids = torch.tensor([[2, 3, 4, 0]])
            self.assertEqual(model(ids).shape, (1, 4, 8))
        mask = ids != 0
        with patch.object(model.layers[0], "forward", wraps=model.layers[0].forward) as first:
            model(ids, mask)
            self.assertEqual(first.call_args.args[1].shape, (1, 1, 4))
        with patch.object(model.layers[0], "forward", wraps=model.layers[0].forward) as first:
            model(ids)
            self.assertIsNone(first.call_args.args[1])
        padded = torch.tensor([[2, 3, 4, 0, 0, 0]])
        torch.testing.assert_close(model(ids, mask)[:, :3], model(padded, padded != 0)[:, :3], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
