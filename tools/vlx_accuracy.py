"""Step 4 of docs/vlx_decide_2b/TODO.md: how far VLX-Decide's W8A8 pass drifts from FP32.

The checkpoint ships no DI / MADI question data, so the question set is built from the official
contract instead (``vlx_decide/contract.py``, ``compat/core_format.py``): choice questions with 2 to 20
options, noul and 3 to 5 level score questions, over JSON states of the kinds the model reads (support
tickets, UI elements, robot candidates, forms). Same seed, same questions.

    python tools/vlx_accuracy.py generate --n 240 --seed 20261211 --out /tmp/vlx_questions.json
    python tools/vlx_accuracy.py evaluate --questions /tmp/vlx_questions.json \
        --out docs/vlx_decide_2b/step4_accuracy.json --golden 12

``evaluate`` runs both sides in numpy: FP32 (``fake_quant=False``) and the W8A8 contract model
(``fake_quant=True``, what the lowering and the golden model are checked against), then -- for the
first ``--golden`` questions -- the real golden model on the descriptors the board would run.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy/kv260/sw"))

import numpy as np  # noqa: E402

import vlx_decide as V  # noqa: E402

TIERS = ("free", "pro", "team", "enterprise")
QUEUES = {"billing": "Billing and refunds", "technical": "A broken feature or an outage",
          "sales": "Plans, quotes and upgrades", "abuse": "Spam, fraud or harassment",
          "account": "Sign-in, seats and permissions", "shipping": "Delivery and returns",
          "privacy": "Data export and deletion", "legal": "Contracts and compliance",
          "onboarding": "Setup and first steps", "integrations": "Third-party connections"}
ACTIONS = {"open": "Open the item", "close": "Close the dialog", "retry": "Retry the request",
           "cancel": "Cancel the flow", "confirm": "Confirm the change", "back": "Go back one step",
           "search": "Focus the search box", "filter": "Open the filter panel",
           "download": "Download the file", "share": "Share with a teammate",
           "undo": "Undo the last edit", "settings": "Open the settings page",
           "delete": "Delete the selection", "duplicate": "Duplicate the selection",
           "expand": "Expand the details", "collapse": "Collapse the details",
           "sort": "Sort by the shown column", "pay": "Continue to payment",
           "save": "Save and stay", "submit": "Submit the form"}
OBJECTS = ("red mug", "blue bottle", "steel bolt", "paper cup", "wooden block", "green cable",
           "glass jar", "black remote", "white sponge", "orange ball", "metal lid", "plastic tray")
VERBS = ("pick", "push", "place", "hand over", "slide", "lift")
TOOLS = {"search_web": "Look the fact up online", "read_file": "Open the local file",
         "run_code": "Run the snippet", "send_mail": "Send the drafted mail",
         "query_db": "Query the warehouse", "call_api": "Call the internal API",
         "summarize": "Summarize the thread", "translate": "Translate the text"}
SEVERITY = (("none", "low", "medium", "high", "critical"), ("low", "medium", "high"),
            ("info", "warning", "error", "fatal"), ("minor", "major", "blocker"))
API = ("/v1/orders/4821 timed out after 30 s, twice.", "The webhook returned 502 six times this hour.",
       "Search latency went from 40 ms to 2.4 s since the deploy.", "The nightly export wrote 0 rows.",
       "Login fails for SSO users on the eu-west tenant.", "The invoice PDF is blank for one customer.")
FIELDS = ("amount", "due_date", "vendor", "invoice_id", "currency", "tax_id")
PAGES = ("checkout", "settings/integrations", "inbox", "reports/monthly", "profile/security")


def _state(rng: random.Random, kind: str) -> dict:
    """A JSON state of one of the shapes the model reads."""
    if kind == "ticket":
        return {"user_message": rng.choice(
            ("I was charged twice for my April subscription.",
             "The dashboard will not load since this morning.",
             "We need 20 more seats before Monday.",
             "Someone keeps posting spam in the team channel.",
             "Can I get an invoice with our VAT number on it?",
             "The CSV export is missing the last column.")),
            "account_tier": rng.choice(TIERS),
            "open_tickets": rng.randrange(0, 5),
            "region": rng.choice(("eu-west", "us-east", "ap-south"))}
    if kind == "screen":
        return {"page": rng.choice(PAGES), "element": rng.choice(list(ACTIONS.values())),
                "bbox": [rng.randrange(0, 1200), rng.randrange(0, 800), rng.randrange(40, 300),
                         rng.randrange(20, 120)],
                "modal_open": rng.random() < 0.3, "theme": rng.choice(("light", "dark"))}
    if kind == "robot":
        return {"task": f"{rng.choice(VERBS)} the {rng.choice(OBJECTS)}",
                "visible_objects": rng.sample(OBJECTS, k=rng.randrange(2, 5)),
                "gripper": rng.choice(("open", "closed")), "battery": round(rng.uniform(0.2, 1.0), 2)}
    if kind == "form":
        return {"form": rng.choice(("invoice", "expense", "purchase order")),
                "field_label": f"{rng.choice(FIELDS).replace('_', ' ').title()}",
                "value": rng.choice(("12.00", "2026-12-11", "ACME Ltd", "billed twice", "")),
                "filled": rng.randrange(0, 6), "locale": rng.choice(("en-US", "de-DE", "zh-CN"))}
    if kind == "incident":
        return {"api": rng.choice(API), "since": rng.choice(("5 minutes", "2 hours", "yesterday")),
                "customers_affected": rng.randrange(0, 5000),
                "rollback_ready": rng.random() < 0.5}
    return {"text": rng.choice(API), "count": rng.randrange(0, 100)}


def _choice(rng: random.Random, n_opt: int, pool: dict) -> dict:
    keys = rng.sample(list(pool), k=min(n_opt, len(pool)))
    while len(keys) < n_opt:                          # more options than pool keys: numbered ones
        keys.append(f"option_{len(keys)}")
    criteria = {}
    for k in keys:
        text = pool.get(k)
        criteria[k] = None if text is None or rng.random() < 0.1 else text
    return {"type": "choice", "criteria": criteria}


def generate(n: int = 240, seed: int = 20261211) -> list[dict]:
    """~n questions: half choice (2..20 options), a quarter noul, a quarter score."""
    rng = random.Random(seed)
    out: list[dict] = []
    kinds = ["choice"] * 3 + ["noul"] * 2 + ["score"] * 2          # 3/7 / 2/7 / 2/7
    while len(out) < n:
        kind = kinds[len(out) % len(kinds)]
        q: dict = {"type": kind}
        if kind == "choice":
            roll = rng.random()
            n_opt = rng.randrange(2, 6) if roll < 0.5 else (rng.randrange(6, 13) if roll < 0.85
                                                            else rng.randrange(13, 21))
            if rng.random() < 0.35:
                q = _choice(rng, n_opt, QUEUES)
                q["instructions"] = "Select the right support queue."
                state = _state(rng, rng.choice(("ticket", "incident")))
            elif rng.random() < 0.5:
                q = _choice(rng, n_opt, ACTIONS)
                q["instructions"] = "Which action should be taken next?"
                state = _state(rng, "screen")
            elif rng.random() < 0.6:
                q = _choice(rng, n_opt, TOOLS)
                q["instructions"] = "Pick the tool that fits the request."
                state = _state(rng, rng.choice(("incident", "ticket")))
            else:
                q = _choice(rng, n_opt, {o: None for o in OBJECTS})
                q["instructions"] = "Which object matches the task?"
                state = _state(rng, "robot")
        elif kind == "noul":
            if rng.random() < 0.5:
                q = {"type": "noul", "instructions": rng.choice(
                    ("Does this ticket require urgent escalation?",
                     "Is this request a bug report?",
                     "Should the run be rolled back?",
                     "Is another customer approval needed?"))}
            else:
                q = {"type": "noul", "instructions": "Does the value fit the field?",
                     "criteria": {"false": "No, it does not fit", "true": "Yes, it fits"}}
            state = _state(rng, rng.choice(("ticket", "incident", "form", "screen")))
        else:
            levels = rng.choice(SEVERITY)[: rng.randrange(3, 6)]
            q = {"type": "score", "instructions": rng.choice(
                ("Rate the issue severity.", "How confident are you in this answer?",
                 "How urgent is this change?")), "criteria": list(levels)}
            state = _state(rng, rng.choice(("ticket", "incident", "robot")))
        out.append({"id": f"q{len(out):03d}", "state": state, "question": q})
    return out


# ------------------------------------------------------------------ metrics


def distribution(answer: dict, keys: list[str]) -> np.ndarray:
    """The option probabilities of an answer in code order (noul: false, true)."""
    if answer["type"] == "noul":
        return np.array([1.0 - answer["noul"], answer["noul"]], dtype=np.float64)
    return np.array([answer["probabilities"][k] for k in keys], dtype=np.float64)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats, with q clamped away from 0."""
    q = np.clip(q, 1e-12, None)
    return float(np.sum(p * np.log(np.clip(p, 1e-12, None) / q)))


def confidence(answer: dict, p: np.ndarray) -> float:
    """The probability the reported answer carries (choice: the winner, noul: the reported side)."""
    if answer["type"] == "noul":
        return float(max(answer["noul"], 1.0 - answer["noul"]))
    return float(p.max())


def ece(pairs: list[tuple[float, float]], bins: int = 10) -> float:
    """Expected calibration error of ``(confidence, correct)``: 1 - agreement treated as accuracy."""
    if not pairs:
        return float("nan")
    total = len(pairs)
    err = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        part = [(c, ok) for c, ok in pairs if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not part:
            continue
        conf = sum(c for c, _ in part) / len(part)
        acc = sum(ok for _, ok in part) / len(part)
        err += len(part) / total * abs(conf - acc)
    return err


def summarise(rows: list[dict]) -> dict:
    """Agreement, KL, ECE and logit drift per question kind, from the per-question rows."""
    out = {}
    for kind in ("choice", "noul", "score", "all"):
        part = [r for r in rows if kind == "all" or r["kind"] == kind]
        if not part:
            continue
        agree = [r for r in part if r["same_top"]]
        diffs = np.array([r["max_logit_diff"] for r in part])
        kls = np.array([r["kl"] for r in part])
        e = ece([(r["confidence"], 1.0 if r["same_top"] else 0.0) for r in part])
        entry = {"questions": len(part), "top1_agreement": len(agree) / len(part),
                 "kl_mean": float(kls.mean()), "kl_max": float(kls.max()),
                 "logit_max_diff_mean": float(diffs.mean()), "logit_max_diff_max": float(diffs.max()),
                 "ece": e}
        if kind in ("noul", "all"):
            nu = [r for r in part if r["kind"] == "noul"]
            if nu:
                entry["noul_p_true_abs_diff_mean"] = float(np.mean([r["p_true_diff"] for r in nu]))
                entry["noul_side_agreement"] = float(np.mean([r["same_side"] for r in nu]))
        if kind in ("score", "all"):
            sc = [r for r in part if r["kind"] == "score"]
            if sc:
                entry["score_abs_diff_mean"] = float(np.mean([r["score_diff"] for r in sc]))
                entry["score_abs_diff_max"] = float(np.max([r["score_diff"] for r in sc]))
        if kind in ("choice", "all"):
            ch = [r for r in part if r["kind"] == "choice"]
            if ch:
                entry["choice_options_mean"] = float(np.mean([r["options"] for r in ch]))
        out[kind] = entry
    return out


# ----------------------------------------------------------------- evaluate


def evaluate(args) -> int:
    from transformers import AutoTokenizer
    from tars_mini import llm as L
    from tars_mini import qwen_ref as Q
    from tars_mini.golden import Machine

    ckpt = args.ckpt
    questions = json.loads(Path(args.questions).read_text())
    if args.limit:
        questions = questions[: args.limit]
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False)
    m1, m2 = "⁣SYS⁣", "⁣USR⁣"
    t3 = tok.apply_chat_template([{"role": "system", "content": m1}, {"role": "user", "content": m2}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
    sys_pre, rest = t3.split(m1)
    user_mid, asuf = rest.split(m2)
    sys.path.insert(0, str(ROOT / "tools"))
    import export_kv260 as E
    codes, _ = E.answer_codes(tok)
    tmp = Path(args.work)
    tmp.mkdir(parents=True, exist_ok=True)
    E.write_readout(ckpt, tmp)
    ro = V.load_readout(tmp)
    fast = V.load_tokenizer(ckpt)
    manifest = {"answer_codes": codes, "sys_prefix": sys_pre, "user_mid": user_mid,
                "assistant_suffix": asuf}

    cfg = Q.make_config(Q.CFG_2B, Q.LAYERS_08B, vocab=Q.VOCAB_08B)
    t0 = time.time()
    w = Q.load_weights(ckpt, cfg, embed=True)
    print(f"weights {len(w)} tensors ({time.time() - t0:.0f} s), {len(questions)} questions", flush=True)

    rows, skipped, lowered = [], [], None
    for i, item in enumerate(questions):
        q = V.normalize_question(item["question"])
        try:
            ids, last, _ = V.prepare(fast, manifest, item["state"], q)
        except ValueError as exc:                       # no option token / prompt too long
            skipped.append({"id": item["id"], "reason": str(exc)})
            continue
        if len(ids) > args.max_tokens:
            skipped.append({"id": item["id"], "reason": f"{len(ids)} tokens > {args.max_tokens}"})
            continue
        x = w["embed_tokens.weight"][np.asarray(ids)]
        t1 = time.time()
        fp32 = Q.run_reference(cfg, w, x, [len(ids)], fake_quant=False, head=False, noncausal=True)
        a32, r32 = V.decide(ro, q, fp32.final[0], last)
        w8 = Q.run_reference(cfg, w, x, [len(ids)], fake_quant=True, head=False, noncausal=True)
        a8, r8 = V.decide(ro, q, w8.final[0], last)
        p32, p8 = distribution(a32, q.keys), distribution(a8, q.keys)
        row = {"id": item["id"], "kind": q.kind, "options": len(q), "prompt_len": len(ids),
               "same_top": int(np.argmax(p32)) == int(np.argmax(p8)),
               "kl": kl(p32, p8), "confidence": confidence(a8, p8),
               "max_logit_diff": float(np.max(np.abs(r8["total"] - r32["total"]))),
               "prob_diff_mean": float(np.mean(np.abs(p8 - p32))),
               "fp32_top": int(np.argmax(p32)), "w8a8_top": int(np.argmax(p8))}
        if q.kind == "noul":
            row["p_true_diff"] = abs(a32["noul"] - a8["noul"])
            row["same_side"] = (a32["noul"] >= 0.5) == (a8["noul"] >= 0.5)
        if q.kind == "score":
            row["score_diff"] = abs(a32["score"] - a8["score"])
        rows.append(row)
        if args.golden and len(rows) <= args.golden:
            if lowered is None:                          # a lowering per question: Program.build caches
                lowered = dict(bytes=3 << 30, scratch=L.min_scratch_bytes(cfg, args.max_tokens,
                                                                         noncausal=True))
            t2 = time.time()
            low = L.QwenLowering(cfg, w, max_tokens=args.max_tokens, ddr_bytes=lowered["bytes"],
                                 head=False, queue_cap=1 << 18, scratch_bytes=lowered["scratch"],
                                 keep_layers=False, noncausal=True)
            low.input(x, 0)
            low.chunk(0, len(ids))
            ddr, qa, cnt = low.p.build()
            del low.w                                    # the machine's copy needs the room
            m = Machine(bytearray(ddr), gemv_only=True)
            st = m.run_queue(qa, cnt)
            assert st.done and st.err_code == 0, st
            y_g = low.final_of(m.ddr, len(ids))
            ag, rg = V.decide(ro, q, y_g, last)
            pg = distribution(ag, q.keys)
            row["golden"] = {"descriptors": cnt,
                             "same_top_vs_fp32": int(np.argmax(pg)) == int(np.argmax(p32)),
                             "same_top_vs_w8a8_ref": int(np.argmax(pg)) == int(np.argmax(p8)),
                             "max_logit_diff_vs_w8a8_ref": float(np.max(np.abs(rg["total"]
                                                                               - r8["total"]))),
                             "max_row_diff_vs_w8a8_ref": float(np.max(np.abs(y_g[-1]
                                                                            - w8.final[0][-1])))}
            print(f"    golden: {cnt} descriptors, {time.time() - t2:.0f} s, "
                  f"same_top_vs_fp32 {row['golden']['same_top_vs_fp32']}, "
                  f"max row diff {row['golden']['max_row_diff_vs_w8a8_ref']:.2e}", flush=True)
            del low, m, ddr, y_g
        print(f"[{i + 1}/{len(questions)}] {row['id']} {q.kind:6s} P={len(ids):3d} "
              f"same_top {row['same_top']} kl {row['kl']:.2e} dlogit {row['max_logit_diff']:.3f} "
              f"({time.time() - t1:.0f} s)", flush=True)
        if len(rows) % 20 == 0:                          # keep partial work
            Path(args.out).write_text(json.dumps({"summary": summarise(rows), "rows": rows,
                                                  "skipped": skipped}, indent=1))
    report = {"questions": len(rows), "skipped": skipped, "max_tokens": args.max_tokens,
              "summary": summarise(rows), "rows": rows}
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=240)
    g.add_argument("--seed", type=int, default=20261211)
    g.add_argument("--out", default="/tmp/vlx_questions.json")
    e = sub.add_parser("evaluate")
    e.add_argument("--questions", default="/tmp/vlx_questions.json")
    e.add_argument("--out", default=str(ROOT / "docs/vlx_decide_2b/step4_accuracy.json"))
    e.add_argument("--ckpt", default=str(Path.home() / "models" / "VLX-Decide-1.0-2B"))
    e.add_argument("--work", default="/tmp/vlx_accuracy_work")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--max-tokens", type=int, default=320)
    e.add_argument("--golden", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "generate":
        qs = generate(args.n, args.seed)
        Path(args.out).write_text(json.dumps(qs, indent=1))
        print(f"wrote {len(qs)} questions to {args.out}")
        return 0
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
