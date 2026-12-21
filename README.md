# MiniMax-H3 shared-device VAE decode

Reproduction for [vLLM-Omni #11001](https://github.com/vllm-project/vllm-omni/pull/11001). All clips are generated. The only reference input is [coast-input.mp4](coast-input.mp4), a 360-frame trim of coast-15.mp4. The original has 362 frames (15.083 s) and exceeds the reference limit, returning HTTP 400. The trimmed video and audio each last exactly 15 s. Each distinct output is stored once. Each M4A is the corresponding AAC stream copied without re-encoding.

Video | Audio | Frames at 24 fps | Video / audio seconds | Video end minus audio end (ms)
--- | --- | ---: | ---: | ---:
[coast-5.mp4](coast-5.mp4) | [coast-5.m4a](coast-5.m4a) | 124 | 5.166667 / 5.175 | -8.333
[coast-15.mp4](coast-15.mp4) | [coast-15.m4a](coast-15.m4a) | 362 | 15.083333 / 15.075 | 8.333
[ref-coast-2.mp4](ref-coast-2.mp4) | [ref-coast-2.m4a](ref-coast-2.m4a) | 362 | 15.083333 / 15.075 | 8.333

## Observations

Case | Arm | Sample | HTTP | Client (s) | Shared peak after handoff (MiB) | Cleanups | MP4 SHA-256 prefix
--- | --- | --- | ---: | ---: | ---: | ---: | ---
coast-5 | base | repeat1 | 200 | 99.295 | 21911 | 0 | 3cbb7cfb314a
coast-5 | base | repeat2 | 200 | 98.771 | 21911 | 0 | 3cbb7cfb314a
coast-15 | base | repeat1 | 200 | 481.351 | 27172 | 0 | 5a502576dc8e
coast-15 | base | repeat2 | 200 | 481.282 | 27172 | 0 | 5a502576dc8e
coast-5 | off | repeat1 | 200 | 99.262 | 22149 | 0 | 3cbb7cfb314a
coast-5 | off | repeat2 | 200 | 98.490 | 22150 | 0 | 3cbb7cfb314a
coast-15 | off | repeat1 | 200 | 483.346 | 27172 | 0 | 5a502576dc8e
coast-15 | off | repeat2 | 200 | 483.899 | 27171 | 0 | 5a502576dc8e
coast-5 | on | repeat1 | 200 | 99.176 | 19386 | 16 | 3cbb7cfb314a
coast-5 | on | repeat2 | 200 | 98.827 | 19626 | 16 | 3cbb7cfb314a
coast-15 | on | repeat1 | 200 | 486.326 | 19905 | 16 | 5a502576dc8e
coast-15 | on | repeat2 | 200 | 479.413 | 19904 | 16 | 5a502576dc8e
ref-coast-2 | base | warmup | 500 | 177.989 | 32753 | 0 | OOM
ref-coast-2 | off | warmup | 500 | 177.975 | 32750 | 0 | OOM
ref-coast-2 | on | warmup | 200 | 193.455 | 19744 | 16 | ce208dd64d2c
ref-coast-2 | on | full1 | 200 | 121.532 | 19744 | 16 | ce208dd64d2c
ref-coast-2 | on | full2 | 200 | 120.467 | 19743 | 16 | ce208dd64d2c

[Machine-readable observations](results.json) include request fields, relative event times, allocator peak logs, device samples, checksums and decoded stream measurements. OOM ends the series. A failed request has no playable file. Identical hashes identify byte-equal outputs. Warmup, successful repeats and failures are separate populations. No speedup is inferred.

- base uses the image plus only [#12735](https://github.com/vllm-project/vllm-omni/pull/12735) for the SHM endpoints. off adds #11001 and omits the option. on uses the same files as off and enables Stage 1 cleanup. All retain stock component residency.
- Single A3 Lite host, 16 dies of 32 GiB each. Driver 26.2.rc1.b090, CANN 9.3.0.P253, torch 2.13.0+cpu, torch-npu 2.13.0.post1, vLLM 0.35.0+empty, vLLM-Ascend 0.30.0.post2.dev232+ge1ee54b6c, MindIE-SD 3.3.4 and transformers 5.19.0.
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) from one local snapshot. The metadata digest covers configuration and index checksums and file size listings. The upstream weight revision was unavailable. TP8 encoder on dies 0–7, INT8 DiT with distributed layerwise offload and Ulysses 8 × AllGatherKV 2 on all dies, tiled VAE on dies 8–15.
- Client time covers the synchronous HTTP call. Stage times come from the response. The difference between wall time and the sum of stages includes request handling, scheduling, encoding and transport. Handoff events report orchestrator time. Worker cleanup times overlap. No added rank barrier. A vLLM-Ascend warning about this Omni option can coexist with successful Stage 1 cleanup events.
- The allocator peak is the reporting worker's measurement. For failures the allocator message is from the first observed failing worker. Device memory comes from npu-smi at roughly 2.7 s intervals. Each trace shows the maximum of each column across dies 8–15, starting 12 seconds before the Stage 1 → 2 log. Peaks can fall between samples.
- Full FFmpeg decode, first and last timestamps and frame interval checks cover both streams. End skew uses stream start plus duration. The acceptance criteria are a valid response, both streams decodable, start and end skew within one frame and exact MP4/YUV420p/PCM identity on matching successful arms. This does not establish perceptual quality.

## Reproduce

Use a fresh full vLLM-Omni checkout at image revision 994626880 for each arm. Fetch the two PR heads including history. Select the same ARM in the build and serving shells.

```bash
git fetch origin refs/pull/12735/head refs/pull/11001/head
export ARM=on
set -eo pipefail
ARM=${ARM:-on}
[[ "$ARM" == base || "$ARM" == off || "$ARM" == on ]]
IMAGE=99462688089bd489a7016c823a3f564690062f93
SHM=8d59c543ccf0a0fac4d996ee8b8b0d1b3bbe86af
PR=2dba595de55e2e4b21f4d22cfa9fd0537f22d595
R=vllm_omni/diffusion/worker/diffusion_model_runner.py
Y=vllm_omni/deploy/minimax_h3_disaggregated_16card_agkv2.yaml
K=vllm_omni/distributed/omni_connectors/kv_transfer_manager.py
test "$(git rev-parse HEAD)" = "$IMAGE"
git diff --quiet
git diff --cached --quiet
git diff "$SHM^" "$SHM" -- "$R" "$Y" "$K" | git apply --index
if [[ "$ARM" != base ]]; then
    git diff "$PR^" "$PR" -- "$R" | git apply --index
fi
git diff --cached --name-only | xargs sha256sum | sha256sum
```

The three-file digest should be 3e7af831ba335b81540f47ec43a1ee9e16ae5e9ed49a790402917e491ee87fd0 for base and 56fe6696b1753a6768caea3d8ea4f3ca597c269b567124f617ed404138f201a0 for off/on.

Use quay.io/ascend/vllm-omni:nightly-20261221-9946268-a3 (manifest sha256:bf87e1d700e62db5bbe3587015d9570108a54eb921bdbc50de66d8d3e1fd4e98). Mount the three staged files read-only at the matching paths under /vllm-workspace/vllm-omni. Expose all dies, driver, model, 128 GiB shared memory and a writable work directory. Set MODEL to the weights root. Mount the following logging configuration as /etc/h3-runner-logging.json.

```json
{
  "version": 1,
  "disable_existing_loggers": false,
  "formatters": {
    "vllm": {
      "()": "vllm.logging_utils.NewLineFormatter",
      "datefmt": "%m-%d %H:%M:%S",
      "format": "(%(vllm_process_name)s pid=%(process)d) %(levelname)s %(asctime)s [%(fileinfo)s:%(lineno)d] %(message)s",
      "log_level": "DEBUG"
    }
  },
  "handlers": {
    "vllm": {
      "class": "logging.StreamHandler",
      "formatter": "vllm",
      "level": "DEBUG",
      "stream": "ext://sys.stdout"
    }
  },
  "loggers": {
    "vllm": {
      "handlers": [
        "vllm"
      ],
      "level": "DEBUG",
      "propagate": false
    },
    "vllm_omni.diffusion.worker.diffusion_model_runner": {
      "handlers": [
        "vllm"
      ],
      "level": "DEBUG",
      "propagate": false
    }
  }
}
```

Restart for each arm and task. Set TASK=fl2va for T2VA or TASK=ref2va for Ref2VA in both shells. The long reference case keeps the original explicit task flag and disables prefix caching.

```bash
cd /vllm-workspace/vllm-omni
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=80000 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True MINDIE_SD_FA_TYPE=ascend_laser_attention
export HCCL_NPU_SOCKET_PORT_RANGE=auto MIMALLOC_PURGE_DELAY=0 VLLM_LOGGING_LEVEL=DEBUG
export VLLM_NO_USAGE_STATS=1 MPLBACKEND=Agg ASCEND_WORK_PATH=/evidence/ascend
export VLLM_LOGGING_CONFIG_PATH=/etc/h3-runner-logging.json
export TASK=${TASK:-fl2va} RELEASE=0
if [[ "$ARM" == on ]]; then RELEASE=1; fi
CFG=$(python - <<'PY'
import json, os
task = os.environ["TASK"]
c = {str(i): {"task_type": task} for i in range(3)}
c["0"]["gpu_memory_utilization"] = 0.375
if task == "ref2va":
    c["0"]["enable_prefix_caching"] = False
if os.environ["RELEASE"] == "1":
    c["1"]["additional_config"] = {"empty_cache_before_stage_end": True}
print(json.dumps(c))
PY
)
opts=()
if [[ "$TASK" == ref2va ]]; then opts=(--task-type ref2va); fi
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 19421 "${opts[@]}" \
  --deploy-config vllm_omni/deploy/minimax_h3_disaggregated_16card_agkv2.yaml \
  --stage-overrides "$CFG" --stage-init-timeout 1800 --init-timeout 1800
```

Wait for readiness. In a second shell set REF to the downloaded coast-input.mp4 and MODEL to the same model identifier. Send one request at a time. The two-step T2VA requests warm the service before each pair of measured 50-step requests. The reference case uses 2 steps per request to exercise decode. Use a new output directory for each arm.

```bash
set -eo pipefail
request() {
  local name=$1 n=$2 seconds=$3 task=$4
  local prompt="A documentary shot of waves breaking against a rocky coastline at dawn, with the sound of crashing surf and distant seabirds."
  local -a fields=(-F seed=1101 -F width=1344 -F height=768)
  local extra="{\"task\":\"t2va\",\"duration\":$seconds.0}"
  if [[ "$task" == ref2va ]]; then
    prompt="Use the reference clip as the visual and audio reference. Continue the scene with the same subject, camera style, and ambient sound."
    fields=(-F seed=2101 -F short_edge=768 --form-string "model=$MODEL" -F "input_references=@$REF;type=video/mp4")
    extra='{"task":"ref2va","duration":15.0,"preencode_mp4":true}'
  fi
  local res
  res=$(curl --noproxy '*' --max-time 7500 -sS -D "$name.headers" -o "$name.mp4" \
    -w '%{http_code} %{time_total}\n' --form-string "prompt=$prompt" \
    -F aspect_ratio=16:9 -F fps=24 -F "num_inference_steps=$n" \
    -F flow_shift=12.0 -F audio_flow_shift=3.0 --form-string "extra_params=$extra" \
    "${fields[@]}" http://127.0.0.1:19421/v1/videos/sync) || return
  echo "$name $res"
  if [[ $res != 200* ]]; then mv "$name.mp4" "$name.error"; return 1; fi
}
if [[ "$TASK" == fl2va ]]; then
  request warm5 2 5 t2va
  request quality5a 50 5 t2va
  request quality5b 50 5 t2va
  request warm15 2 15 t2va
  request quality15a 50 15 t2va
  request quality15b 50 15 t2va
else
  for label in warmup full1 full2; do
    request "$label" "${STEPS:-2}" 15 ref2va
  done
fi
```

Verify an evidence download from the directory containing SHA256SUMS.

```bash
sha256sum -c SHA256SUMS
for f in *.mp4; do
  ffprobe -v error -show_streams "$f"
  ffmpeg -v error -xerror -i "$f" -map 0:v:0 -map 0:a:0 -f null -
done
```
