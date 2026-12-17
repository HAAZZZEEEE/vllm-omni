# MiniMax-H3 generated output and request records for vLLM-Omni #11825

This bundle covers the native Ulysses head-width option. It contains the unmodified model-generated MP4, measurement records for both revisions and commands to repeat the comparison. The output illustrates a single input and seed. Use it for byte equality and track checks only.

## Verify the records

Run these commands from the evidence directory with Python 3, FFmpeg and ffprobe installed.

```bash
python3 verify.py
ffmpeg -nostdin -v error -xerror -i generated.mp4 -map 0:v:0 -map 0:a:0 -f null -
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames,start_time,duration -of json generated.mp4
```

All 24 measured responses were rehashed individually. They have identical contents, so the bundle stores one complete copy as `generated.mp4`. Each row of `raw.jsonl` binds that file to its revision, case, repetition, SHA-256, byte count, track metadata and rank records. All responses passed full video and audio decoding. H.264 has 124 frames at 24 fps and lasts 5.166667 seconds. AAC lasts 5.175 seconds at 32 kHz. Both streams start at zero. The 8.3 ms duration difference is the same for both revisions. Equality is specific to these runs.

## Checkouts and environment

- Base and merge base `ce6901b5a9cc07d130be2c989cec47e70b92d729` in vllm-project/vllm-omni.
- Candidate `3febb118986c0f726fed5b40f4cf371824da7185` in HAAZZZEEEE/vllm-omni.
- Ascend950DT, 96 GiB per device, one host. Devices 0–3 for USP4 and 0–7 for USP8. Driver 25.6.rc3.1, CANN 9.3.0.P253.
- `quay.io/ascend/vllm-omni:nightly-20261213-883c8dc-a5`, vLLM 0.35.0+empty, torch 2.13.0+cpu, torch_npu 2.13.0.post1, MindIE-SD 3.3.4, diffusers 0.42.1. Each checkout's Python source took precedence over the image. The local image ID was `sha256:86af1aa277b0e88c7e00e743464e9d6f6faf7b1e13496222980b14b5f48b5126`.
- The same local MiniMax-H3 model was mounted read-only for every service. The copy lacked a revision identifier. The SHA-256 values below cover configuration files only.

```text
5a587fe13b2371427415ac892463142683aefcd8d322e274a3a095eac37ac7d2  model_index.json
74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae  transformer/config.json
```

## Reproduce

Use the same local MiniMax-H3 model and the same hardware for both checkouts. Set `EVIDENCE` to the absolute path of this directory and `MODEL` to the model directory. Run the server in the checkout for the selected case. In a second shell on the same host, wait for the server to be ready and run the client in a fresh output directory. Set `USP` to the same value in both shells.

```bash
# Server in the candidate checkout
USP=8 MODEL="$MODEL" bash "$EVIDENCE/reproduce.sh" wide

# Client from a fresh output directory
USP=8 bash "$EVIDENCE/reproduce.sh" client
```

Stop the server between cases. Run the following sequence separately for USP4 and USP8. Each service handles two repetitions, each with a separate 2-step warmup immediately before a 50-step measured request. Only compare requests with the same order and position within the service. The first and second repetitions share one process. The reverse sweep uses new processes. The sweeps also included separate diagnostics outside timed requests. The first attempt to start the reverse USP4 base warmup stopped before sending a request when another worker appeared on each device. The trial resumed after ownership checks showed only the expected workers. Each measured request passed the same worker check.

| Case | Checkout | Chunks | USP4 effective path | USP8 effective path |
|---|---|---|---|---|
| base | Base | 7 | 7 groups of 2 | Ordinary exchange |
| off | Candidate | 7 | 7 groups of 2 | Ordinary exchange |
| wide | Candidate | 3 | [2,10,2] | [1,5,1] |

Forward order was base, off, wide. Reverse order was wide, off, base. The separate USP4 `edge` server and `client edge` command run a 2-step [1,12,1] routing check. We excluded this check and all diagnostic runs from latency comparisons. On USP8 the count-only path falls back because each single-head slice is 1.152 MiB per peer and tensor. Explicit widths allow this size. All other correctness checks still apply.

`request.json` contains the form fields sent to `/v1/videos/sync`. The script reproduces the service options and request without instrumentation. We set `HCCL_ALGO='allgather:sole{level0=mesh}'` for all arms after a large AllGather timed out on the unmodified base. AllToAll used CCU_SCHED. Text encoder offload and local tiled VAE decoding were held fixed.

## Interpret the evidence

- `requests.csv` records client seconds until the complete response, server OmniTiming fields and the largest rank allocation observed during the attention measurement interval. `stages.csv` reports medians and maxima for the four measured requests per case. One diffusion stage included encoding and postprocessing. The API received the encoded bytes. No separate encoding or postprocessing timer was available.
- `raw.jsonl` preserves curl timing, byte count, OmniTiming values, per-rank path counts and per-rank peak allocated bytes. Read-only observers counted the native runner and ordinary pre-attention calls. They reset peak stats at the first DiT attention and recorded the peak at the end of the last one. Rank span is host elapsed time across that interval, including the work between attention calls. Device execution can extend beyond this host interval. This interval excludes VAE decoding. Timed requests used no profiler.
- `diagnostic-routes.jsonl` records two-step and four-step checks. The first use of overlap also executes a reference call to check exact equality on all ranks. Each measured request then executes 50 layers × 50 steps per rank. No extra reference calls enter measured counts.
- `windows.csv` contains the middle 14 layers (blocks 19–32) from a 16-layer CANN trace in step two of a separate four-step run. `rank.csv` gives means over those layers and over all rank/layer observations. All times are milliseconds on each worker's own device clock. Compare within the same world size. These observations are correlated.
- `window = lead + fa + gap + tail` runs from the first input AllToAll to the end of the last output AllToAll. Lead ends at first FA start. Gap sums the time between FAs. Tail starts at the end of the last FA. Last O is just the last output collective. `visible = a2a - overlap`, where overlap is the intersection with FA intervals. Collectives can include waiting for other ranks. Intersections are temporal and do not measure useful bandwidth or time saved. Pack denotes the Q/K/V AsStrided intervals on the native path. Empty pack fields indicate an unmeasured quantity.
- The hardware evidence covers strict Ulysses, BF16, dense FLASH_ATTN and this one H3 request. No model-general gain, full-service memory peak or support for other backends is inferred.

OpenAI Codex assisted with the implementation, test tooling, measurements, analysis and documentation.
