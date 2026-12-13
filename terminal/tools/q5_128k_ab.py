"""Compare Qwen4 GGUF decode arms on one GPU, with an optional grounded recall check.

Run against an installed model's config and a local strata executable. The second
pack is optional. Results and per-arm engine logs go to a fresh output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from strata_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))
from strata_control import drafting, transfer, user_args  # noqa: E402

WORKLOADS = {
    "qa": "Explain in detail how to diagnose slow decode on a single GPU. Use the reference material and cite exact section headings. Write at least 800 words.",
    "summary": "Write a detailed 800-word summary in Chinese of the reference material. Include hardware limits and how to tell decode from prefill.",
    "code": "Write a complete Python benchmark harness for the inference server described above. Include comments, tests and examples. Continue for at least 800 words.",
}
ARMS = ("dflash2", "page4", "mtp", "plain", "bf16", "retry", "q4hc", "q4hc2", "ub1", "ub2", "ub3", "ub4",
        "pw8", "pw9", "pw10", "hclast", "hcsib", "noworker", "expdec", "smp4", "smp5", "smp6",
        "q4hc2kv4", "q4hc2kv8",
        "q4hc2r49", "q4hc2r65", "q4hc2r98", "q4hc2r131",
        "q4hc2c32", "q4hc2c33", "q4hc2c37", "q4hc2c38",
        "q4draft", "q8draft", "q4def", "retryhc", "aov", "aovhc", "aovretry",
        "retry5", "retry7", "retry8", "retryc30", "retryc40", "retryhcs4", "retryhcs5", "retryhcs7",
        "retryhcs8", "retryhcc30", "retryhcbig",
        "pcie29", "qsa-halve", "qsa-hybrid", "qsa-retry",
        "qsa-spec4", "qsa-spec8", "qsa-conf30", "qsa-conf40", "kq-split", "tc2", "tc3", "tc5", "tc2db",
        "tc2hc8", "tc2hc8db", "tapout", "tsum", "l2pf", "hc1", "qfhc", "side1", "aov",
        "rt2", "rt3", "rt5", "rt8", "s8", "s8c25", "s8c30")
ARMS += ("lookup2", "lookup3")


def load_tokenizer(path: Path) -> Tokenizer:
    config = json.loads((path / "tokenizer.json").read_text())
    vocab = json.loads((path / "vocab.json").read_text())
    return Tokenizer(sorted(vocab, key=vocab.get), (path / "merges.txt").read_text().splitlines(),
                     json.loads((path / "token_type.json").read_text()), config["pre"],
                     config.get("special_ids"), config.get("normalizer"))


def cases(tok: Tokenizer, context: int) -> tuple[list[int], list[tuple[str, str, str | None]]]:
    header = tok.encode("<|im_start|>user\nUse the reference material and registry below.\n", parse_special=True)
    paths = ("DETAILS.md", "QWEN4_35B.md", "TERMINAL_LAUNCH.md", "MULTI_GPU.md", "MODELS.md", "QUANTS.md", "AMD_HIP.md")
    filler = []
    for name in paths:
        filler.extend(tok.encode((ROOT / "docs" / name).read_text(encoding="utf-8") + "\n\n"))
    records: list[list[str]] = [[], [], []]
    questions = [(name, prompt, None) for name, prompt in WORKLOADS.items()]
    rng = random.Random(128)
    for index, code in enumerate(rng.sample(range(100_000, 999_999), 80)):
        project = f"ORBIT-{index:03d}"
        answer = str(code)
        if index < 40:
            records[index % 3].append(f"Registry: project {project} has audit code {code}.\n")
            tag = "single"
        else:
            alias = f"NOVA-{index:03d}"
            records[index % 3].append(f"Registry: project {project} is filed as {alias}.\n")
            records[(index + 1) % 3].append(f"Registry: the audit code for file {alias} is {code}.\n")
            tag = "join"
        questions.append((f"{tag}-{index:03d}", quality_question(project), answer))
    for index in range(80, 120):
        questions.append((f"missing-{index:03d}", quality_question(f"ORBIT-{index:03d}"), "UNKNOWN"))
    groups = [tok.encode("\n\n" + "".join(group) + "\n\n") for group in records]
    padding = context - 128 - len(header) - sum(map(len, groups))
    if padding <= 0 or len(filler) < padding:
        raise ValueError(f"Reference needs {padding} filler tokens, has {len(filler)}")
    prefix = header
    last = 0
    for fraction, group in zip((0.1, 0.5, 0.9), groups):
        end = int(padding * fraction)
        prefix.extend(filler[last:end])
        prefix.extend(group)
        last = end
    prefix.extend(filler[last:padding])
    return prefix, questions


def quality_question(project: str) -> str:
    return f"What is the audit code for project {project}? Return only its six-digit code or UNKNOWN if the registry does not supply one."


def score_answer(answer: str, expected: str) -> dict:
    codes = set(re.findall(r"\b[0-9]{6}\b", answer))
    # A reason after UNKNOWN is valid, as long as it does not assert an audit code.
    unknown = not codes and bool(re.match(r"^[\s`*_\"'.]*UNKNOWN\b", answer, re.IGNORECASE))
    correct = unknown if expected == "UNKNOWN" else codes == {expected}
    return {"answer": answer, "expected": expected, "correct": correct,
            "unsupported": bool(codes - {expected}), "no_answer_error": expected == "UNKNOWN" and not correct}


def engine_args(config: dict, arm: str, second_pack: Path | None, context: int,
                expert_cache: int | None = None) -> list[str]:
    base = drafting.strip_mtp_flags(drafting.strip_draft_flags(config["args"]))
    args = ["--serve", "--batch", "0", "--max-context", str(context),
            "--prompt-cache", "3", "--conversation-cache-mib", "0"]
    if expert_cache is not None:
        args += ["--expert-cache", str(expert_cache)]
    if arm in ("plain", "mtp"):
        args += ["--spec", "3"]
        if arm == "mtp":
            args += ["--mtp", config["qwen4_mtp"], "--spec-min-p", "0.5"]
        else:
            args += ["--suffix-draft", "0", "--lookup-max-t", "0"]
    else:
        root = Path(base[base.index("--pack") + 1]).parents[1]
        pack = second_pack if arm == "bf16" else drafting.qwen4_converted_path(root)
        if arm == "q4draft":
            pack = root / "dflash2" / "qwen4-35b-a3b-dflash2.q4_0.pack"
        elif arm == "q8draft":
            pack = root / "dflash2" / "qwen4-35b-a3b-dflash2.q8_0.pack"
        spec, conf = 6, 0.35
        if arm in ("s8", "s8c25", "s8c30"):
            spec = 8
            conf = {"s8c25": 0.25, "s8c30": 0.30}.get(arm, 0.35)
        if arm in ("retry5", "retry7", "retry8"):
            spec = int(arm[-1])
        if arm in ("retryhcs4", "retryhcs5", "retryhcs7", "retryhcs8"):
            spec = int(arm[-1])
        if arm in ("retryc30", "retryc40"):
            conf = 0.30 if arm.endswith("30") else 0.40
        if arm == "retryhcc30":
            conf = 0.30
        if arm in ("smp4", "smp5", "smp6"):
            conf = 0.0
        if arm.startswith("q4hc2c"):
            conf = int(arm[len("q4hc2c"):]) / 100
        if arm == "qsa-spec4":
            spec = 4
        elif arm == "qsa-spec8":
            spec = 8
        elif arm == "qsa-conf30":
            conf = 0.30
        elif arm == "qsa-conf40":
            conf = 0.40
        args += ["--draft", "dflash2", "--draft-model", str(pack), "--draft-fallback", "none",
                 "--mtp-draft-vocab", str(root / "dflash2" / "draft_vocab.bin"), "--draft-tap", "block-input",
                 "--spec", str(spec), "--draft-conf", str(conf)]
        if arm == "tapout":
            args[args.index("--draft-tap") + 1] = "output"
        if arm in ("lookup2", "lookup3"):
            args += ["--lookup-chain", arm[-1]]
        if arm == "pcie29":
            args += ["--pcie-frac", "0.29"]
        if arm in ("smp4", "smp5", "smp6"):
            args += ["--spec-min-p", str(int(arm[-1]) / 10)]
        if arm == "retryhcbig":
            args += ["--expert-cache", "6400", "--kv-resident", "20480"]
        if arm == "q4hc2kv4":
            args += ["--kv", "q4_0"]
        elif arm == "q4hc2kv8":
            args += ["--kv", "k8v4"]
        elif arm == "q4hc2r49":
            args += ["--kv-resident", "49152"]
        elif arm == "q4hc2r65":
            args += ["--kv-resident", "65536"]
        elif arm == "q4hc2r98":
            args += ["--kv-resident", "98304"]
        elif arm == "q4hc2r131":
            args += ["--kv-resident", "131072"]
        elif arm in ("pw8", "pw9", "pw10"):
            args += ["--pool-workers", arm[2:]]
        elif arm == "hclast":
            args += ["--host-core", "last"]
        elif arm == "hcsib":
            args += ["--host-core", "sibling"]
        elif arm == "noworker":
            args += ["--no-host-worker"]
        if arm in ("retry", "retryhc", "aovretry", "retry5", "retry7", "retry8", "retryc30", "retryc40",
                   "retryhcs4", "retryhcs5", "retryhcs7", "retryhcs8", "retryhcc30", "retryhcbig",
                   "qsa-retry", "rt2", "rt3", "rt5", "rt8"):
            args += ["--draft-second-pack", str(second_pack)]
    return user_args.merge(base, args)


def generate(proc: subprocess.Popen, ids: list[int], limit: int, prefix_length: int) -> tuple[list[int], dict]:
    start = time.monotonic()
    proc.stdin.write(f"GEN {limit} pin={prefix_length} temperature=0 " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    tokens, times = [], []
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "T":
            tokens.append(int(fields[1]))
            times.append(time.monotonic())
        if fields[0] == "ERR":
            raise RuntimeError(line.strip())
        if fields[0] == "DONE":
            _, n, prompt, prefill, decode, finish, accepted, offered, reused, hits, lookups, *_ = fields
            if int(prompt) != len(ids) or finish not in ("length", "stop") or len(tokens) != int(n):
                raise RuntimeError(f"Unexpected engine result for {len(ids)} prompt tokens: {line.strip()}")
            gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))
            return tokens, {"prompt_tokens": int(prompt), "n": int(n), "finish": finish, "prefill_ms": float(prefill),
                            "decode_ms": float(decode), "reused": int(reused), "accepted": int(accepted),
                            "offered": int(offered), "hits": int(hits), "lookups": int(lookups),
                            "ttft_ms": (times[0] - start) * 1000 if times else None,
                            "gap_p95_ms": gaps[int(0.95 * (len(gaps) - 1))] if gaps else None,
                            "tps": int(n) * 1000 / float(decode) if float(decode) > 0 else None}
    raise RuntimeError(f"Engine exited before completing a request: {proc.poll()}")


def paired_rate_change(base: dict, arm: dict, key: str) -> dict:
    changes = [int(arm[name][key]) - int(base[name][key]) for name in sorted(base.keys() & arm.keys())]
    n = len(changes)
    # Two 97.5% Wilson intervals for discordant pair rates give a conservative 95% interval for their difference.
    z = statistics.NormalDist().inv_cdf(0.9875)
    def interval(value: int) -> tuple[float, float]:
        p = changes.count(value) / n
        center = p + z * z / (2 * n)
        radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        scale = 1 + z * z / n
        return (center - radius) / scale, (center + radius) / scale
    up_min, up_max = interval(1)
    down_min, down_max = interval(-1)
    return {"count": n, "change": statistics.mean(changes), "ci95": [up_min - down_max, up_max - down_min]}


def summarize(rows: list[dict], arms: list[str]) -> dict:
    output = {}
    base_scores = {r["case"]: r for r in rows if r["arm"] == "dflash2" and "correct" in r}
    base_hashes = {(r["round"], r["case"]): r["token_hash"] for r in rows
                   if r["arm"] == "dflash2" and r["case"] in WORKLOADS}
    base_tps = {name: statistics.median(r["tps"] for r in rows if r["arm"] == "dflash2" and r["case"] == name)
                for name in WORKLOADS} if "dflash2" in arms else {}
    for arm in arms:
        selected = [r for r in rows if r["arm"] == arm]
        medians = {case: statistics.median(r["tps"] for r in selected if r["case"] == case) for case in WORKLOADS}
        result = {"median_tps": medians}
        for stage, reused in (("cold", False), ("reused", True)):
            rates = [r["tps"] for r in selected if r["case"] in WORKLOADS and bool(r["reused"]) == reused]
            if rates:
                result[f"{stage}_median_tps"] = statistics.median(rates)
        if base_tps:
            ratios = {name: value / base_tps[name] for name, value in medians.items()}
            result.update(speed_ratio=ratios, geometric_mean_ratio=math.prod(ratios.values()) ** (1 / len(ratios)))
            result["matching_generations"] = sum(
                r["token_hash"] == base_hashes.get((r["round"], r["case"])) for r in selected if r["case"] in WORKLOADS)
        scores = {r["case"]: r for r in selected if "correct" in r}
        if scores:
            no_answer = [r for name, r in scores.items() if name.startswith("missing-")]
            result["quality"] = {"count": len(scores), "correct": sum(r["correct"] for r in scores.values()),
                                 "unsupported": sum(r["unsupported"] for r in scores.values()),
                                 "no_answer_errors": sum(r["no_answer_error"] for r in no_answer),
                                 "no_answer_count": len(no_answer)}
            if base_scores:
                result["quality"]["paired"] = {
                    "correct": paired_rate_change(base_scores, scores, "correct"),
                    "unsupported": paired_rate_change(base_scores, scores, "unsupported"),
                    "no_answer_errors": paired_rate_change(
                        {k: v for k, v in base_scores.items() if k.startswith("missing-")},
                        {k: v for k, v in scores.items() if k.startswith("missing-")}, "no_answer_error"),
                }
                result["quality"]["changed_cases"] = [
                    k for k in scores if scores[k]["correct"] != base_scores[k]["correct"] or
                    scores[k]["unsupported"] != base_scores[k]["unsupported"]]
        output[arm] = result
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--second-pack", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:4])
    parser.add_argument("--context", type=int, choices=(8192, 16384, 32768, 65536, 131072), default=131072)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--expert-cache", type=int, help="pin the same number of expert slots in every arm")
    parser.add_argument("--fixed-routing", action="store_true", help="turn off adaptive swaps and PCIe routing for token parity")
    parser.add_argument("--quality", action="store_true")
    opts = parser.parse_args()
    if {"retry", "retryhc", "aovretry", "retry5", "retry7", "retry8", "retryc30", "retryc40",
        "retryhcs4", "retryhcs5", "retryhcs7", "retryhcs8", "retryhcc30", "retryhcbig", "bf16",
        "qsa-retry", "rt2", "rt3", "rt5", "rt8"}.intersection(opts.arms) and opts.second_pack is None:
        parser.error("bf16 and retry arms need --second-pack")
    if opts.rounds < 1 or len(set(opts.arms)) != len(opts.arms):
        parser.error("use positive rounds and distinct arms")
    config = json.loads(opts.config.read_text())
    tokenizer = load_tokenizer(Path(config["tokenizer"]))
    prefix, prompts = cases(tokenizer, opts.context - 520)
    opts.out.mkdir(parents=True)
    manifest = {"engine": str(opts.engine.resolve()), "engine_sha256": transfer.sha256_file(opts.engine),
                "config": str(opts.config.resolve()), "context": opts.context, "arms": opts.arms,
                "rounds": opts.rounds, "quality": opts.quality, "expert_cache": opts.expert_cache,
                "fixed_routing": opts.fixed_routing,
                "prefix_sha256": hashlib.sha256(",".join(map(str, prefix)).encode()).hexdigest()}
    (opts.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (opts.out / "results.jsonl").open("w", encoding="utf-8") as report:
        for rnd in range(opts.rounds):
            for arm in opts.arms if rnd % 2 == 0 else reversed(opts.arms):
                args = engine_args(config, arm, opts.second_pack, opts.context, opts.expert_cache)
                if opts.fixed_routing:
                    args = user_args.merge(args, ["--adapt-swaps", "0", "--pcie-frac", "0"])
                env = {**os.environ, "STRATA_DECODE_TIMING": "1", "STRATA_KV_RESOLVE_PAGE4": str(int(arm == "page4"))}
                if arm in ("qsa-halve", "qsa-spec4", "qsa-spec8", "qsa-conf30", "qsa-conf40"):
                    env.update(STRATA_QSA_ROWS="0", STRATA_SCORES_HALVE="1")
                if arm in ("qsa-hybrid", "qsa-retry"):
                    env.update(STRATA_QSA_ROWS="1", STRATA_SCORES_HALVE="1")
                if arm == "kq-split":
                    env["STRATA_KQ_SPLIT"] = "1"
                if arm in ("tc3", "tc5"):
                    env["STRATA_DENSE_I8_TC_MIN_T"] = arm[2:]
                elif arm in ("rt2", "rt3", "rt5", "rt8"):
                    env["STRATA_DENSE_I8_TC_MIN_T"] = arm[2:]
                elif arm in ("tc2", "tc2db", "tc2hc8", "tc2hc8db", "q4hc2",
                             "q4hc2kv4", "q4hc2kv8", "q4hc2r49", "q4hc2r65", "q4hc2r98", "q4hc2r131",
                             "q4draft", "q8draft") or arm.startswith("q4hc2c"):
                    env["STRATA_DENSE_I8_TC_MIN_T"] = "2"
                else:
                    # The q4_lite Qwen4 sm_86 build now starts the INT8 TC window at T=2; pin the other arms to the
                    # engine-wide default so "dflash2" keeps being the MMVQ reference it was measured as.
                    env["STRATA_DENSE_I8_TC_MIN_T"] = "9"
                if arm in ("tc2db", "tc2hc8db"):
                    env["STRATA_DENSE_I8_TC_CPASYNC"] = "2"
                if arm in ("tc2hc8", "tc2hc8db"):
                    env["STRATA_HC_Q8"] = "1"
                if arm == "tsum":
                    env["STRATA_TSUM"] = "1"
                if arm == "l2pf":
                    env["STRATA_L2_PF"] = "1"
                if arm == "expdec":
                    env["STRATA_EXPDEC"] = "1"
                if arm == "hc1":
                    env["STRATA_HC_SPLIT"] = "1"
                if arm == "qfhc":
                    env["STRATA_QFUSE_HC"] = "1"
                if arm == "side1":
                    env["STRATA_SIDE_MIXER"] = "1"
                if arm == "aov":
                    env["STRATA_ADAPT_OVERLAP"] = "1"
                    env["STRATA_ADAPT_LAG"] = "0"
                if arm in ("ub1", "ub2", "ub3", "ub4"):
                    env["STRATA_UBTREE"] = arm[-1]
                if arm in ("q4hc", "q4hc2", "ub1", "ub2", "ub3", "ub4", "pw8", "pw9", "pw10", "hclast", "hcsib",
                           "qfhc", "hc1", "tsum", "l2pf", "noworker", "expdec", "smp4", "smp5", "smp6",
                           "q4hc2kv4", "q4hc2kv8", "q4hc2r49", "q4hc2r65", "q4hc2r98", "q4hc2r131", "q4draft", "q8draft", "retryhc", "aovhc", "aovretry", "retryhcs4", "retryhcs5", "retryhcs7",
                           "retryhcs8", "retryhcc30", "retryhcbig", "rt2", "rt3", "rt5", "rt8", "s8", "s8c25", "s8c30"):
                    env["STRATA_HC_Q8_Q4"] = "1"
                elif arm.startswith("q4hc2c"):
                    env["STRATA_HC_Q8_Q4"] = "1"
                elif arm != "q4def":
                    # The q4_lite Qwen4 sm_86 build now starts the q4 HC-Q8 read; keep the other arms on the released read.
                    env["STRATA_HC_Q8_Q4"] = "0"
                if arm == "pcie29":
                    env["STRATA_VERIFY_DEVICE_HITS"] = "0"
                if arm in ("aov", "aovhc", "aovretry"):
                    env["STRATA_ADAPT_OVERLAP"] = "1"
                    env["STRATA_ADAPT_LAG"] = "0"
                log = opts.out / f"{rnd}-{arm}.log"
                with log.open("w", encoding="utf-8") as stderr, subprocess.Popen(
                    [str(opts.engine.resolve()), *args], cwd=config["cwd"], env=env, text=True,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                ) as engine:
                    try:
                        for line in engine.stdout:
                            if line.startswith("READY "):
                                break
                        else:
                            raise RuntimeError(f"Engine did not become ready. See {log}")
                        jobs = prompts[:len(WORKLOADS)]
                        shift = rnd % len(jobs)
                        jobs = jobs[shift:] + jobs[:shift]
                        if opts.quality and rnd == 0:
                            jobs.extend(prompts[len(WORKLOADS):])
                        quality_done = 0
                        for name, question, expected in jobs:
                            tail = tokenizer.encode("\n\n" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                                    parse_special=True)
                            limit = 512 if expected is None else 24
                            tokens, row = generate(engine, prefix + tail, limit, len(prefix))
                            row.update(arm=arm, round=rnd, case=name, pid=engine.pid,
                                       token_hash=hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest())
                            if expected is not None:
                                answer = tokenizer.decode(tokens[:-1] if row["finish"] == "stop" else tokens).strip()
                                row.update(score_answer(answer, expected))
                                quality_done += 1
                            print(json.dumps(row, ensure_ascii=False), file=report, flush=True)
                            if expected is None:
                                print(f"{rnd} {arm} {name}: {row['tps']} tok/s ({row['n']} tokens, {row['reused']} reused)", flush=True)
                            elif quality_done % 20 == 0:
                                print(f"{arm}: scored {quality_done} registry questions", flush=True)
                    finally:
                        engine.terminate()
                        try:
                            engine.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            engine.kill()
    rows = [json.loads(line) for line in (opts.out / "results.jsonl").read_text().splitlines()]
    summary = json.dumps(summarize(rows, opts.arms), indent=2)
    (opts.out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
