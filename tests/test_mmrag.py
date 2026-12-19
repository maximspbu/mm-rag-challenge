import math

import numpy as np
import pytest
from evaluate import metrics as course_metrics

from mmrag.channels.bm25 import BM25
from mmrag.data import Corpus, page_chunks, page_text
from mmrag.evaluation import evaluate, question_metrics
from mmrag.features import StructureFeatures, printed_page_number, referenced_numbers, section_refs
from mmrag.fusion import Fuser, apply_rerank, rank_pages, zscore
from mmrag.text import query_tokens, tokenize
from mmrag.tuning import coordinate_ascent, default_config, leave_one_doc_out


def page(doc, pid, text, blocks=()):
    return {"doc_id": doc, "page_id": pid, "image": f"images/{doc}/{pid}.jpg", "ocr_text": text, "blocks": list(blocks)}


@pytest.fixture
def corpus(tmp_path):
    pages = [page("d", 0, "Annual report\nIntroduction to the company"),
             page("d", 1, "Revenue table\nTable 2: revenue by region 1,234.5\n2"),
             page("d", 2, "Figure 3 shows growth of revenue\n3"),
             page("d", 3, "Page 4 of 4 appendix")]
    qs = [{"question_id": "q1", "doc_id": "d", "question": "What is the revenue in Table 2?", "split": "dev",
           "category": "table", "relevant": [1]},
          {"question_id": "q2", "doc_id": "d", "question": "What does Figure 3 show on page three?", "split": "dev",
           "category": "visual", "relevant": [2]}]
    return Corpus(pages, qs, tmp_path)


def test_tokenize_numbers_and_plural():
    assert tokenize("Revenues were 1,234.5 USD") == ["revenue", "were", "1234.5", "usd"]
    assert "9" in query_tokens("What animals appear on page nine?")
    assert "the" not in query_tokens("the revenue")


def test_page_text_falls_back_to_blocks():
    p = page("d", 0, "  ", [{"type": "text", "text": "hello", "bbox": [0, 0, 1, 1]}])
    assert page_text(p) == "hello"


def test_chunks_cover_text_and_tables():
    words = " ".join(f"w{i}" for i in range(400))
    p = page("d", 0, "Title\n" + words, [{"type": "table", "text": "a b c d e f g", "bbox": [0, 0, 1, 1]}])
    chunks = page_chunks(p, words=160, stride=100)
    assert chunks[0].startswith("Title\na b c")
    assert any("w399" in c for c in chunks)


def test_referenced_numbers():
    assert referenced_numbers("How many signatures are on page 15 and page 16?", 20)[0] == [15, 16]
    assert referenced_numbers("What animals appear on page nine?", 20)[0] == [9]
    assert referenced_numbers("Which group in Slide 4?", 20)[0] == [4]
    assert referenced_numbers("name on the first page", 20)[0] == [1]
    assert referenced_numbers("last page summary", 20)[0] == [20]
    assert referenced_numbers("charts in the first 10 pages", 20)[1] == 10
    assert referenced_numbers("pages 3-5", 20)[0] == [3, 4, 5]


def test_printed_page_number():
    assert printed_page_number(page("d", 0, "Case 1 Page 6 of 16\nbody")) == 6
    assert printed_page_number(page("d", 0, "body\n12")) == 12
    assert printed_page_number(page("d", 0, "no numbers here")) is None


def test_structure_features(corpus):
    feats = StructureFeatures(corpus)
    f = feats(corpus.questions[1])
    pos, ref = f["pos"], f["ref"]
    assert pos[2] == 1.0  # «page three» → page_id 2 (и напечатанный номер 3)
    assert ref.tolist() == [0, 0, 1, 0]  # подпись «Figure 3»
    assert feats(corpus.questions[0])["ref"].tolist() == [0, 1, 0, 0]


def test_section_refs():
    assert section_refs("How many quizzes are there in units 4, 5, and 6 combined?") == [
        ("unit", 4), ("unit", 5), ("unit", 6)]
    assert section_refs("what are the names of Unit 1 and Unit 2?") == [("unit", 1), ("unit", 2)]
    assert section_refs("What is in chapter two?") == [("chapter", 2)]
    assert section_refs("chapters 2-4") == [("chapter", 2), ("chapter", 3), ("chapter", 4)]


def test_bm25_prefers_matching_page():
    bm = BM25([tokenize("cats and dogs"), tokenize("revenue revenue growth"), tokenize("")])
    s = bm.scores(tokenize("revenue"))
    assert s.argmax() == 1 and s[2] == 0


def test_rank_pages_ties_prefer_lower_page():
    assert rank_pages(np.array([1.0, 2.0, 2.0, 0.0]), 3) == [1, 2, 0]


def test_apply_rerank_keeps_candidates_on_top():
    first = np.array([3.0, 2.0, 1.0, 0.0])
    rr = np.array([np.nan, 0.1, 0.9, np.nan])
    out = apply_rerank(first, rr, w_rr=5.0)
    assert rank_pages(out, 4)[:2] == [2, 1]


def test_zscore_constant():
    assert zscore([1, 1, 1]).tolist() == [0, 0, 0]


def test_metrics_match_course_evaluator():
    for rel, ranked in [([1], [1, 2, 3, 4, 5]), ([3, 7], [7, 0, 1, 2, 3]), ([9, 8, 1], [0, 2, 4, 5, 6])]:
        ours, ref = question_metrics(rel, ranked), course_metrics(rel, ranked)
        assert math.isclose(ours["recall@5"], float(ref["recall@5"]))
        assert math.isclose(ours["ndcg@5"], ref["ndcg@5"])
        assert ours["mrr@5"] == ref["mrr@5"]


def test_fusion_and_tuning(corpus):
    feats = StructureFeatures(corpus)
    good = {"q1": np.array([0, 5, 0, 0.0]), "q2": np.array([0, 0, 5, 0.0])}
    noise = {"q1": np.array([5, 0, 0, 1.0]), "q2": np.array([5, 0, 0, 1.0])}
    fuser = Fuser({"good": good, "noise": noise}, feats)
    dev = corpus.split("dev")
    cfg = coordinate_ascent(fuser, dev, ["good", "noise"])
    assert evaluate(dev, fuser.rank(dev, cfg))["all"]["recall@5"] == 1.0
    assert cfg["w"]["good"] > 0
    assert default_config(["a"], rerank=True)["rr"] > 0
    assert leave_one_doc_out(fuser, dev, ["good", "noise"])["all"]["count"] == 2


def test_align_mixed_dtypes_fixes_fp32_island():
    import torch

    from mmrag.runtime import align_mixed_dtypes

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)).to(torch.bfloat16)
    model[1].float()  # как linear attention Qwen3.5, оставленное в fp32
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    try:
        model(x)
        raise AssertionError("ожидалась ошибка dtype")
    except RuntimeError:
        pass
    assert align_mixed_dtypes(model) == 1
    y = model(x)
    assert y.dtype == torch.bfloat16 and torch.isfinite(y.float()).all()


def test_reorder_top_keeps_membership():
    import numpy as np

    from mmrag.fusion import rank_pages, reorder_top

    first = np.array([9.0, 8, 7, 6, 5, 4, 3])
    rr = np.array([0.0, 0, 0, 0, 10, 100, np.nan])  # страница 5 вне top-5 не должна попасть в выдачу
    out = reorder_top(first, rr, 5.0)
    assert set(rank_pages(out)) == {0, 1, 2, 3, 4}
    assert rank_pages(out)[0] == 4


def test_pin_heads_to_input_device_hooks_projection_only():
    import torch

    from mmrag.runtime import pin_heads_to_input_device

    model = torch.nn.Sequential()
    model.add_module("body", torch.nn.Linear(4, 4))
    model.add_module("embedding_proj_layer", torch.nn.Linear(4, 2))
    assert pin_heads_to_input_device(model) == 0  # одна карта или CPU — ничего не трогаем
    assert pin_heads_to_input_device(model, target=torch.device("cpu")) == 1
    assert model(torch.ones(1, 4)).device.type == "cpu"


def test_methodology_feature_rules():
    from mmrag.features import asks_people_count, methodology_page

    assert asks_people_count("According to the survey, how many US adults think it's acceptable ...?")
    assert asks_people_count("How many U.S. adults express their opinions on if social media provides an accurate picture?")
    assert not asks_people_count("How many people are there in the images on the cover?")
    assert not asks_people_count("How many charts are shown in the first 10 pages?")
    texts = ["Results\n42% of adults", "Methods\nThe survey was conducted ... margin of sampling error ... landline"]
    assert methodology_page(texts) == 1
    assert methodology_page(["Methods of payment"]) is None


def test_matryoshka_cut_and_st_alignment_on_cpu():
    import torch

    from mmrag.channels.visual import EVIEChannel
    from mmrag.runtime import align_st_modules

    ch = EVIEChannel.__new__(EVIEChannel)
    e = ch._cut(torch.randn(7, 2048))
    assert e.shape == (7, 512) and torch.allclose(e.norm(dim=-1), torch.ones(7), atol=1e-5)
    assert align_st_modules(torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))) == 0


def test_reranker_registry():
    from mmrag.config import Config
    from mmrag.rerank import NemotronReranker, Reranker, make_reranker

    cfg = Config()
    assert type(make_reranker("rerank", cfg, None)) is Reranker
    big, small = make_reranker("nemo_rr8b", cfg, None), make_reranker("nemo_rr1b", cfg, None)
    assert isinstance(big, NemotronReranker) and big.big and big.k == 12
    assert not small.big and small.k == cfg.rerank_k


def test_patch_split_pooling_noop_on_single_device():
    import torch

    from mmrag.rerank import patch_split_pooling

    assert patch_split_pooling(torch.nn.Linear(2, 2)) == 0
