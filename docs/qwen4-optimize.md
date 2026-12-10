# Qwen4 Q5 optimization on an RTX 3080

`qwen4-faster` is the selected single-request preset for Qwen4-35B-A3B `UD-Q5_K_XL` on this machine. It keeps the
128K context limit. The strongest earlier matched result was **197.3 tokens/s median** for short requests after
enabling HC-Q8. The final HTTP retest measured **175.7 tokens/s median** across 12 short requests on the same
machine. Sustained 200 tokens/s was not verified.

The December 9–10, 2026 measurements used one RTX 3080 20 GB at a 280 W power limit and an Intel Xeon E5-2673 v3.
The final comparison and HTTP retest used the installed CUDA `q4_lite` engine 0.1.77 with one request at a time.
The [benchmark issue](https://github.com/Niko1221/Strata/issues/9140) records this run. The
[Qwen4 optimization research issue](https://github.com/Niko1221/Strata/issues/8454) tracks related experiments.

## The saved preset

```sh
strata launch --preset qwen4-faster --yes --no-tui
```

The launch serves on `127.0.0.1:8080`. For this local installation, the preset is stored at
`~/.config/strata/launch-presets/qwen4-faster.json`.

| Setting | Saved value |
| --- | --- |
| Model | Qwen4-35B-A3B `UD-Q5_K_XL` |
| Maximum context | 131,072 tokens |
| KV cache | INT8 with `--kv-resident 65536`. Older cells can stream from host RAM. |
| Drafter | Standalone DFlash2 with the Q4_0 `selq4` pack and block-input taps |
| Speculative decoding | `--spec 6 --draft-conf 0.35` |
| Expert placement | `--expert-cache auto` with the original `expert-profile-40x256.bin` ranking |
| VRAM reserve | `--vram-reserve-mib 512` |
| Decode kernels | `STRATA_HC_Q8_Q4=1` and `STRATA_DENSE_I8_TC_MIN_T=9` |
| Other launch settings | One request at a time, CPU vision, automatic tuning skipped |

The final pass made the KV format, expert cache policy, profile path and VRAM reserve explicit in the preset.
Those settings already applied to the previous launch. The rename from `UD-Q5_K_XL 128K 200 tok/s` to
`qwen4-faster` changed the preset name and filename. It added no throughput gain or change in model output.
The pinned values were verified in the live engine after relaunch, and the renamed preset passed the launch plan.

## Earlier matched decode gains

This same-card A/B isolates `STRATA_HC_Q8_Q4=1`. Both arms used the Q5 model and DFlash2. Pooled decode rate means
total generated tokens divided by total decode time. Prefill is excluded.

| Workload | Released read | HC-Q8 read | Gain |
| --- | ---: | ---: | ---: |
| 12 short requests, 256 output tokens each, median | 190.9 | 197.3 | +3.4% |
| Same short requests, pooled | 189.9 | 194.5 | +2.4% |
| 8K mixed workload, pooled | 173.5 | 184.4 | +6.3% |

Rates are in tokens/s. At a roughly 130K-token prompt, the three workloads gained 3.6%, 4.7% and 4.3% over two
interleaved rounds. These are historical matched results. They were gathered separately from the final HTTP retest.
See [the Qwen4 model notes](QWEN4_35B.md#hc-q8-decode-reads-on-sm_86).

## Final measurements

| Test | Requests | Median decode | Pooled decode |
| --- | ---: | ---: | ---: |
| HTTP short prompts, 38–42 input tokens, 256 output tokens each | 12 | 175.7 | 171.1 |
| Direct engine, about 7.6K input tokens | 6 | 173.3 | 173.0 |
| Direct engine, about 130.5K input tokens | 6 | 149.3 | 151.0 |

Rates are in tokens/s. The fastest request in the final HTTP sweep reached 193.1 tokens/s. The direct-engine
tests used two interleaved rounds. The later requests in each long-prompt group reused its shared prefix.

Cold prefill counts all newly read input tokens and uses the engine's prompt time. Each long-prompt row has two
uncached measurements.

| Input size | Cold prefill rate | Cold prefill time |
| --- | ---: | ---: |
| About 7,585 tokens | 2,336–2,350 tokens/s | 3.23–3.25 s |
| About 130,465 tokens | 2,408–2,411 tokens/s | 54.12–54.17 s |

The four uncached HTTP short prompts took 162–296 ms to prefill.

## Engine changes and candidate results

- The local `sm_86` `q4_lite` source enables the HC-Q8 down projection and clustered up read by default. The
  shipped engine used for the final retest gets `STRATA_HC_Q8_Q4=1` from the preset.
- The dense INT8 Tensor Core threshold stays at `9`. An earlier A/B passed `hc2` instead of `2`, so its supposed
  Tensor Core arm actually ran HC-Q8 alone. With a valid `2`, the 8K median fell from 156.1 to 140.4 tokens/s.
  At about 130K input tokens, 155.4 versus 152.9 tokens/s was within the observed run-to-run spread.
- The original expert ranking won the final mixed-workload comparison. A ranking built from 45 independent
  routing prompts raised pooled short decode from 155.3 to 158.4 tokens/s, reduced 8K decode from 173.0 to
  165.6, and gave 150.7 versus 151.0 near 128K. The ranking changed GPU cache placement while keeping the Q5 weights.
- On-demand KV growth raised pooled short decode from 154.8 to 158.0 tokens/s in the screen. The 8K results
  varied widely. The selected preset keeps 65,536 resident cells. Earlier long-prompt sweeps also compared
  32,768, 49,152, 98,304 and 131,072 resident cells without finding a more consistent gain.
- The tested CPU worker layouts, `--batch 0`, extra kernel switches, draft confidence variants and alternative
  selectors did not give a consistent gain across prompt sizes. The BF16 selector retry and page-4 KV lookup
  remain source experiments. Tree verification was tested on the CLI path and was limited by the QSA indexer's
  roughly 2K-token range on this build. None of these experiments is enabled in the saved preset.

## Generation quality

- The selected preset answered **22 of 24** grounded registry questions at about 130K input tokens. It correctly
  returned `UNKNOWN` for all eight questions without an answer in the prompt. The alternate expert ranking
  answered **21 of 24** correctly and also got all eight unanswerable questions right.
- The earlier 120-question HC-Q8 comparison scored **100/120** with HC-Q8 and **102/120** with the released read.
  The paired difference was **−1.7 percentage points**, with a 95% confidence interval of **−8.9 to +5.7 points**.
  Both arms handled all unanswerable questions correctly. This sample leaves the size and direction of any
  accuracy change uncertain.
- Kernel parity checks matched the released read bit for bit for windows of one through seven tokens and matched
  the `q8_1` activation image. The eight-token window differed by one unit in the last place. The quality checks
  cover factual recall and joining records in long prompts. Writing quality and code correctness were not scored.

## Measurement files

On the benchmark machine, `~/Strata-data/benchmarks/q5-preset-audit-screen/` holds the screening results and
`~/Strata-data/benchmarks/q5-preset-audit-final/` holds the final `manifest.json`, `results.jsonl`, engine logs
and `http-final.txt`. The routing trace and alternate ranking are in `q5-preset-audit-training/` under the same
benchmark directory.
