"""Toy CPU test (random 2-layer Granite, no data, no GPU): save_snapshot writes a loadable bf16 checkpoint with tied
weights stored once, leaves the fp32 training model and its config untouched; FileStream reads in order."""
import json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, GraniteConfig, GraniteForCausalLM

from compress.distill import FileStream, save_snapshot


class _Tok:
    def save_pretrained(self, d):
        open(os.path.join(d, "tokenizer.json"), "w").write("{}")


def main():
    cfg = GraniteConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    m = GraniteForCausalLM(cfg).float()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src"); os.makedirs(src)
        json.dump({"k": 8}, open(os.path.join(src, "selection.json"), "w"))
        out = os.path.join(d, "ckpt_20M")
        save_snapshot(m, _Tok(), out, src, torch.bfloat16, {"step": 1})
        assert os.path.exists(os.path.join(out, "snapshot.json")) and os.path.exists(os.path.join(out, "selection.json"))
        assert all(p.dtype == torch.float32 for p in m.parameters()), "training model must stay fp32"
        assert m.config.dtype != torch.bfloat16, "config dtype must be restored"
        for k, v in m.state_dict().items():
            assert torch.equal(v, before[k]), k
        r = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16)
        assert r.lm_head.weight.data_ptr() == r.get_input_embeddings().weight.data_ptr(), "tying lost"
        for k, v in r.state_dict().items():
            assert torch.equal(v, before[k].to(torch.bfloat16)), k
        size = os.path.getsize(os.path.join(out, "model.safetensors"))
        n_par = sum(p.numel() for p in m.parameters())
        assert size < 2 * n_par * 1.05 + 4096, (size, n_par)   # ~2 bytes/param: embeddings not duplicated
        # FileStream
        ids = torch.arange(10 * 8, dtype=torch.int32).reshape(10, 8)
        f = os.path.join(d, "t.pt"); torch.save({"ids": ids, "meta": {"sha256": "x"}}, f)
        fs = FileStream(f, 8, start=2)
        assert torch.equal(fs.next_batch(3), ids[2:5].long()) and fs.docs_consumed == 5
    print("ok")


if __name__ == "__main__":
    main()
