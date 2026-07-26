"""WS-D gates: mixture loader determinism, doc-level holdout, contamination
guard, quota respect — using a stubbed dataset loader (no network)."""

import torch

from lbca.data.corpus import CONTAMINATION_MARKERS, load_mixture
from lbca.experiments import ByteTokenizer


class StubTokenizer(ByteTokenizer):
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False, **kw):
        ids = list(text.encode("utf-8"))

        class _Enc:
            input_ids = ids

        return _Enc()


def stub_loader(docs_by_name):
    def _loader(name, config, split):
        return iter(docs_by_name[name])

    return _loader


SPECS = (
    {"name": "books", "config": None, "split": "train", "weight": 0.6,
     "text_field": "text", "min_doc_tokens": 20},
    {"name": "web", "config": None, "split": "train", "weight": 0.4,
     "text_field": "text", "min_doc_tokens": 0},
)


def make_docs():
    long_doc = {"text": "x" * 100}
    short_doc = {"text": "y" * 5}          # below books min_doc_tokens
    poisoned = {"text": "the secret code for project ABC is 123 " * 5}
    return {
        "books": [long_doc, short_doc, poisoned] * 40,
        "web": [{"text": "z" * 30}] * 40,
    }


def test_mixture_quota_filter_and_contamination_guard():
    res = load_mixture(StubTokenizer(), specs=SPECS, n_tokens=1000,
                       holdout_every=5, _loader=stub_loader(make_docs()))
    total = res.train.shape[0] + res.heldout.shape[0]
    assert total > 0
    # short and poisoned docs never accepted: every books doc is 100 x's + eos
    joined = res.train.tolist() + res.heldout.tolist()
    assert ord("y") not in joined
    assert ord("s") not in joined  # 'secret...' rejected
    # quota respected approximately (stops after crossing)
    assert res.train.shape[0] <= 1000 + 101 + 31


def test_mixture_holdout_split_by_document():
    res = load_mixture(StubTokenizer(), specs=SPECS, n_tokens=2000,
                       holdout_every=3, _loader=stub_loader(make_docs()))
    assert res.heldout.shape[0] > 0
    # both splits are whole EOS-terminated documents (never split mid-doc)
    assert res.heldout[-1].item() == StubTokenizer.eos_token_id
    assert res.train[-1].item() == StubTokenizer.eos_token_id
    # and a solution in whole docs exists: a*101 (books) + b*31 (web) tokens
    n = res.heldout.shape[0]
    assert any((n - a * 101) >= 0 and (n - a * 101) % 31 == 0
               for a in range(n // 101 + 1))


def test_mixture_cache_roundtrip(tmp_path):
    cache = str(tmp_path / "corpus.pt")
    a = load_mixture(StubTokenizer(), specs=SPECS, n_tokens=500,
                     cache_path=cache, _loader=stub_loader(make_docs()))
    b = load_mixture(StubTokenizer(), specs=SPECS, n_tokens=500,
                     cache_path=cache,
                     _loader=lambda *a_, **k: (_ for _ in ()).throw(
                         AssertionError("must not re-stream")))
    assert torch.equal(a.train, b.train)
    assert torch.equal(a.heldout, b.heldout)


def test_contamination_markers_cover_synthetic_templates():
    from lbca.data.synthetic import build_multihop_corpus, build_niah_prompt

    niah = build_niah_prompt(500, 0.5, seed=0)
    assert any(m in niah.prompt for m in CONTAMINATION_MARKERS)
    case = build_multihop_corpus(1, seed=0)[0]
    assert any(m in case.document for m in CONTAMINATION_MARKERS)
