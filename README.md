# MiniMax-H3 on shared A3 Lite devices

[MindIE-SD #1221](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1221) · [Stage events, requests and stream hashes](results.json) · [File hashes](SHA256SUMS)

The generated clips below use a [public generated coast clip](https://raw.githubusercontent.com/HAAZZZEEEE/vllm-omni/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/coast-5.mp4) for Ref2VA and its [first frame](coast-first.png) for FL2VA. The paired MP4 hashes match for both tasks. Both rows of each pair link to the same file, named for the first (off) run. All four arms use the same code and a fresh service. Each sends a two-step warmup followed by one 50-step request. Only Stage 1 cache release varies within a pair.

| 50-step arm | HTTP | Workers releasing | S0 s | S1 s | S2 s | Client s | Decode MiB | Generated media |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fl2va-off | 200 | 0 | 0.386 | 98.281 | 5.576 | 104.470 | [22260](fl2va-off-full1.csv) | [Video](fl2va-off.mp4) · [Audio](fl2va-off.m4a) |
| fl2va-on | 200 | 16 | 0.373 | 97.581 | 5.477 | 103.766 | [19288](fl2va-on-full1.csv) | [Video](fl2va-off.mp4) · [Audio](fl2va-off.m4a) |
| ref2va-off | 200 | 0 | 11.013 | 249.956 | 5.605 | 267.565 | [25841](ref2va-off-full1.csv) | [Video](ref2va-off.mp4) · [Audio](ref2va-off.m4a) |
| ref2va-on | 200 | 16 | 10.471 | 251.403 | 5.494 | 268.151 | [19410](ref2va-on-full1.csv) | [Video](ref2va-off.mp4) · [Audio](ref2va-off.m4a) |

S0, S1 and S2 times come from the response stage durations. Click a peak for all 16 dies at each poll. Decode MiB is the largest whole-device sample across dies 8–15 between the Stage 1 → 2 handoff and client completion. The CSV uses seconds since the client request began. Windows 0 and 1 end at the first and second handoffs. The polling interval varies. A missing sample is unknown, and short spikes may be missed. Runner allocator peaks are process counters in GiB. The event records retain relative times and omit identifying data. All MP4 streams were decoded. Timestamps measure stream alignment. Semantic synchronization was not evaluated. No throughput or general latency claim is made.

## Reproduction

Use the [bilingual example](https://gitcode.com/Ascend/MindIE-SD/blob/c7b5d757412566ddda3bc5def2eecfc30bf00662/examples/minimax-h3/infer.md) sections 3.2.3 and 4.2–4.3. One A3 Lite host, 16 dies with 32 GiB each, serial requests. Use the same MiniMax-H3 snapshot for each pair. Stage 0 uses TP8 and budget 0.375 on dies 0–7. The INT8 DiT uses layerwise offload and 8 × 1 × 2 sequence parallelism on all dies. Stage 2 uses eight-way video decode on dies 8–15. The checkpoint's upstream revision was unavailable.

The image was `quay.io/ascend/vllm-omni:nightly-20261221-9946268-a3` with vLLM 0.35.0 and MindIE-SD 3.3.4. It ran a mounted Omni source archive of `33cb41a328be6c3f5a8d49b2ed9578abb7a0ed64`, based on [the merged SHM configuration](https://github.com/vllm-project/vllm-omni/blob/8448b06b83fd0c0620eb6a738a91bc5b323e8b72/vllm_omni/deploy/minimax_h3_disaggregated_16card_agkv2.yaml) plus [#11001](https://github.com/vllm-project/vllm-omni/pull/11001). There is no #11618 component change. The published 64778cdd5 differs from this test checkout only in HunyuanImage3 code and its test. To reconstruct the H3 source from the published patch in a clean vllm-omni clone, fetch the PR commit from the fork and apply its single change to the test base.

~~~bash
git fetch https://github.com/HAAZZZEEEE/vllm-omni.git 64778cdd593de88f843267f3b2242e3e65952849
git switch --detach 8448b06b83fd0c0620eb6a738a91bc5b323e8b72
git cherry-pick --no-commit 64778cdd593de88f843267f3b2242e3e65952849
~~~

In the selected tree, set MODEL and DEPLOY_CONFIG as in the example. Set RECORDS to this evidence directory and ARM to a row name. Use the environment variables and launch command in section 3.2.3 with the stage overrides from the selected group. For event logging, also set `VLLM_LOGGING_LEVEL=DEBUG` and `VLLM_LOGGING_CONFIG_PATH=$RECORDS/runner-logging.json`. Omit global `--task-type`. The off arm omits Stage 1 additional_config. Use the two recorded forms in order, replacing the prompt in the example with the public prompt recorded in results.json. First send 2 steps and then 50. The seeds are 1101 for FL2VA and 2101 for Ref2VA. No prefix-cache or preencode override was applied.

~~~bash
curl -fL 'https://raw.githubusercontent.com/HAAZZZEEEE/vllm-omni/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/coast-5.mp4' -o coast-5.mp4
sha256sum -c SHA256SUMS
for f in *.mp4; do
  ffmpeg -v error -xerror -nostdin -i "$f" -map 0:v -map 0:a -f null -
done
~~~
