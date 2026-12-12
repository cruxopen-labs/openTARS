"""VLX-Decide's host side (deploy/kv260/sw/vlx_decide.py): the prompt, the option index, the readout.

The pure-numpy half runs everywhere; the last test needs the 4.5 GB checkpoint and the FP32 reference
run of docs/vlx_decide_2b/step1_reference.json, and is skipped when they are absent.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/kv260/sw"))

import vlx_decide as V  # noqa: E402

CKPT = Path.home() / "models" / "VLX-Decide-1.0-2B"
REF = ROOT / "docs/vlx_decide_2b/step1_reference.json"

CHOICE = {"type": "choice", "instructions": "Select the right support queue.",
          "criteria": {"billing": "Billing & refunds", "technical": None, "sales": "Upgrades"}}
NOUL = {"type": "noul", "instructions": "Does this ticket need escalation?"}
SCORE = {"type": "score", "instructions": "Rate it.", "criteria": ["low", "medium", "high"]}
STATE = {"user_message": "Charged twice.", "account_tier": "pro"}
CODES = ["A", "B", "C"]


def test_choice_prompt_matches_the_contract():
    text = V.user_prompt(STATE, CHOICE, CODES)
    assert text == (
        'State:\n{"user_message": "Charged twice.", "account_tier": "pro"}\n\nQuestion:\n'
        "Select the right support queue.\n\nOptions:\n"
        "A: billing: Billing & refunds\nB: technical\nC: sales: Upgrades\n\n"
        "Reply with only the code of the best option.")


def test_empty_state_and_default_instructions():
    text = V.user_prompt("", {"type": "noul"}, CODES)
    assert "State:\n(empty)\n" in text and V.DEFAULT_INSTRUCTIONS in text
    assert text.split("Options:\n")[1].startswith("A: No / false\nB: Yes / true\n")


def test_a_string_state_is_not_json_encoded_and_json_keeps_unicode():
    assert "State:\nplain text\n" in V.user_prompt("plain text", NOUL, CODES)
    assert '"m": "é"' in V.user_prompt({"m": "é"}, NOUL, CODES)


def test_score_question_becomes_a_choice_over_its_levels():
    q = V.normalize_question(SCORE)
    assert q.kind == "score" and q.keys == ["0", "1", "2"] and q.descriptions == ["low", "medium", "high"]
    assert V.user_prompt(STATE, q.rendered, CODES).split("Options:\n")[1] == (
        "A: low\nB: medium\nC: high\n\nReply with only the code of the best option.")


def test_noul_keys_are_false_then_true():
    q = V.normalize_question(NOUL)
    assert q.keys == ["false", "true"] and q.descriptions == list(V.NOUL_DESCRIPTIONS)


@pytest.mark.parametrize("bad", [
    {}, {"type": "other"}, {"type": "choice", "criteria": {}},
    {"type": "choice", "criteria": {1: "x"}}, {"type": "noul", "criteria": {"maybe": "x"}},
    {"type": "score", "criteria": ["only"]}, {"type": "choice", "criteria": {"a": float("nan")}},
])
def test_invalid_questions_raise(bad):
    with pytest.raises(ValueError):
        V.normalize_question(bad)


def test_render_puts_the_chat_template_pieces_around_the_turn():
    manifest = {"answer_codes": CODES, "sys_prefix": "<s>", "user_mid": "|", "assistant_suffix": "<a>"}
    assert V.render(manifest, STATE, NOUL) == (
        "<s>" + V.SYSTEM_PROMPT + "|" + V.user_prompt(STATE, NOUL, CODES) + "<a>")


def test_option_spans_cut_each_option_text():
    text = V.user_prompt(STATE, CHOICE, CODES)
    spans = V.option_spans(text, CODES, 3)
    assert [text[lo:hi] for lo, hi in spans] == ["billing: Billing & refunds", "technical",
                                                 "sales: Upgrades"]


def test_option_spans_reject_a_prompt_without_the_option_lines():
    assert V.option_spans("no options here", CODES, 3) is None
    assert V.option_spans("x\nOptions:\nA: one\n", CODES, 1) is None      # no reply line to end at


def test_option_index_is_an_overlap_not_containment_test():
    # a token that starts before an option and ends inside it belongs to it: it carries the leading space
    spans = [(4, 10), (12, 15)]
    idx = V.option_index([(0, 4), (2, 5), (4, 7), (7, 10), (10, 12), (12, 15), (0, 0)], spans, 2)
    assert idx == [-1, 0, 0, 0, -1, 1, -1]


def test_option_index_shift_maps_prompt_characters_onto_expanded_text():
    spans = [(0, 2)]
    assert V.option_index([(0, 2)], spans, 1) == [0]
    assert V.option_index([(5, 7)], spans, 1, shift=5) == [0]
    assert V.option_index([(5, 7)], spans, 1) == [-1]


def test_last_positions_take_the_final_token_and_mark_absent_options():
    assert V.last_positions([-1, 0, 0, -1, 1], 2) == [2, 4]
    assert V.last_positions([-1, -1], 2) == [-1, -1]


def _weights(hidden=4, n=3, dim=2, gate=1.0, temperature=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return {"readout": rng.normal(size=(V.MAX_OPTIONS, hidden)).astype(np.float32),
            "pointer_query": rng.normal(size=(dim, hidden)).astype(np.float32),
            "pointer_key": rng.normal(size=(dim, hidden)).astype(np.float32),
            "pointer_gate": np.array([gate], np.float32), "temperature": temperature}


def test_readout_is_code_plus_pointer_over_the_temperature():
    w = _weights(gate=0.5, temperature=2.0)
    h = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    r = V.readout(w, h, [1, 2, -1])
    last = h[-1]
    code = (w["readout"][:3] @ last) / 2.0
    q = w["pointer_query"] @ last
    k = np.stack([h[1], h[2], np.zeros(4)]) @ w["pointer_key"].T
    ptr = 0.5 * (k @ q) / math.sqrt(2) / 2.0
    assert np.allclose(r["code"], code, atol=1e-6)
    assert np.allclose(r["pointer"], ptr, atol=1e-6)
    assert np.allclose(r["total"], code + ptr, atol=1e-6)
    assert r["probabilities"].sum() == pytest.approx(1.0) and r["pointer"][2] == pytest.approx(0.0)


def test_a_zero_gate_leaves_the_code_readout_alone():
    w = _weights(gate=0.0)
    h = np.random.default_rng(1).normal(size=(5, 4)).astype(np.float32)
    r = V.readout(w, h, [0, 1, 2])
    assert np.allclose(r["total"], r["code"]) and np.allclose(r["pointer"], 0.0)


def test_softmax_is_shift_invariant_and_reaches_the_reference_probabilities():
    w = _weights()
    h = np.zeros((2, 4), np.float32)
    r = V.readout(w, h, [0, 1])
    p = np.exp(r["total"] - r["total"].max())
    assert np.allclose(r["probabilities"], p / p.sum())


def test_answers_have_the_official_shapes():
    q = V.normalize_question(SCORE)
    ans = V.to_answer(q, [0.25, 0.5, 0.25])
    assert ans["type"] == "score" and ans["score"] == pytest.approx(1.0)
    assert ans["probabilities"] == {"0": 0.25, "1": 0.5, "2": 0.25}
    assert ans["legend"] == {"0": "low", "1": "medium", "2": "high"}
    assert 0.0 < ans["confidence"] < 1.0                  # a spread over 3 levels, not a certainty

    choice = V.to_answer(V.normalize_question(CHOICE), [0.1, 0.2, 0.7])
    assert choice["choice"] == "sales" and choice["type"] == "choice"
    assert choice["probabilities"]["sales"] == pytest.approx(0.7) and choice["confidence"] > 0

    noul = V.to_answer(V.normalize_question(NOUL), [0.3, 0.7])
    assert noul == {"type": "noul", "noul": pytest.approx(0.7)}


def test_answers_are_normalised_and_reject_bad_probabilities():
    q = V.normalize_question(NOUL)
    assert V.to_answer(q, [3.0, 7.0])["noul"] == pytest.approx(0.7)
    for bad in ([0.0, 0.0], [1.0], [-1.0, 2.0], [float("nan"), 1.0]):
        with pytest.raises(ValueError):
            V.to_answer(q, bad)


@pytest.mark.skipif(not (CKPT / "tokenizer.json").exists() or not REF.exists(),
                    reason="needs the 4.5 GB VLX-Decide checkpoint and the FP32 reference run")
def test_the_host_side_reproduces_the_official_fp32_run(tmp_path):
    """Prompt, token ids, option index and readout against docs/vlx_decide_2b/step1_reference.json."""
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT / "tools"))
    import export_kv260 as E

    ref = json.loads(REF.read_text())
    tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=False)
    codes, ids = E.answer_codes(tok)
    assert codes[:3] == ["A", "B", "C"] and len(codes) == V.MAX_OPTIONS
    assert len(set(ids)) == V.MAX_OPTIONS

    m1, m2 = "⁣SYS⁣", "⁣USR⁣"
    t3 = tok.apply_chat_template([{"role": "system", "content": m1}, {"role": "user", "content": m2}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
    sys_pre, rest = t3.split(m1)
    user_mid, asuf = rest.split(m2)

    # exactly what export writes to readout.npz, then loaded back through load_readout
    E.write_readout(CKPT, tmp_path)
    w = V.load_readout(tmp_path)
    assert w["readout"].shape == (255, 2048) and w["pointer_query"].shape == (256, 2048)

    fast = V.load_tokenizer(CKPT)                  # tokenizers.Tokenizer: ids and offsets, no transformers
    hidden = _final_rows(ref["runs"]["fp32"]["single"])
    for key, entry in ref["runs"]["fp32"]["single"].items():
        manifest = {"answer_codes": codes, "sys_prefix": sys_pre, "user_mid": user_mid,
                    "assistant_suffix": asuf}
        state, question = ref["record"]["state"], ref["record"]["questions"][key]
        got_ids, last, text = V.prepare(fast, manifest, state, question)
        assert text == entry["prompt"], f"{key}: prompt text differs from the official render"
        assert got_ids == entry["input_ids"], f"{key}: token ids differ"
        assert last == entry["option_last_pos"], f"{key}: option last positions differ"
        q = V.normalize_question(question)
        assert q.keys == entry["keys"] and len(q) == len(last)
        answer, r = V.decide(w, q, hidden[key], last)
        assert np.allclose(r["code"], entry["code_logits_valid"], atol=2e-5)
        assert np.allclose(r["pointer"], entry["pointer_logits_valid"], atol=2e-5)
        assert np.allclose(r["total"], entry["combined_logits_valid"], atol=2e-5)
        assert np.allclose(r["probabilities"], entry["probabilities"], atol=2e-6)
        assert answer["type"] == entry["answer"]["type"]


def _final_rows(entries: dict) -> dict[str, np.ndarray]:
    """The FP32 final-norm rows of each reference prompt, from the backbone alone (no readout)."""
    from tars_mini import qwen_ref as Q
    cfg = Q.make_config(Q.CFG_2B, Q.LAYERS_08B, vocab=Q.VOCAB_08B)
    w = Q.load_weights(CKPT, cfg, embed=True)
    out = {}
    for key, entry in entries.items():
        ids = np.asarray(entry["input_ids"])
        ref = Q.run_reference(cfg, w, w["embed_tokens.weight"][ids], [len(ids)],
                              fake_quant=False, head=False, noncausal=True)
        out[key] = ref.final[0]
    return out
