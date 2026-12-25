# MiniMax-H3 component residency on A3 Lite

The linked outputs are model-generated MiniMax-H3 video and audio. This is a Ref2VA comparison for [vLLM-Omni #11618](https://github.com/vllm-project/vllm-omni/pull/11618). One service at a time, one request at a time. Each group starts a fresh service for one warmup and up to two consecutive full requests. All rows retain the preset's distributed layerwise DiT offload. A and B compare component residency with cache release absent. C and D repeat this comparison with explicit cache release enabled. D versus A includes both changes.

| Run | Duration (s) | #12735 | #11618 | #11001 |
| --- | ---: | --- | --- | --- |
| P | 15 | No | No | No |
| A | 15 | Yes | No | No |
| B | 15 | Yes | Yes | No |
| C | 15 | Yes | No | Yes |
| D | 15 | Yes | Yes | Yes |
| A5, B5 | 5 | Yes | B5 only | No |

The reference videos were already public. Download the exact [15-second input](https://github.com/HAAZZZEEEE/vllm-omni/blob/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/coast-input.mp4) and [short input](https://github.com/HAAZZZEEEE/vllm-omni/blob/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/coast-5.mp4). Verify their SHA-256 values against [the input manifest](https://github.com/HAAZZZEEEE/vllm-omni/blob/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/SHA256SUMS). Both contain video and audio. The short comparison uses the 5-second input and adds video decoder part probes.

The C and D warmup outputs are byte-identical to the previously published clip and audio. The table links directly to those files. The reused_files map in results.json resolves their local names. [SHA256SUMS](SHA256SUMS) covers the files in this directory. Each linked file represents all requests with that digest.

## Observations

| Group | Sample | HTTP | Client s | DiT 0–7 | DiT 8–15 | Decode 8–15 | Cache releases | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [P](P-components.csv) | [warmup](P-warmup-hbm.csv) | 500 | 62.539 | — | — | — | 0 | SHM peer unavailable |
| [A](A-components.csv) | [warmup](A-warmup-hbm.csv) | 500 | 179.489 | 32559 | 30765 | 32624 | 0 | OOM (674 MiB requested, 252.30 MiB free) |
| [B](B-components.csv) | [warmup](B-warmup-hbm.csv) | 500 | 180.458 | 26424 | 21259 | 32749 | 0 | OOM (674 MiB requested, 626.71 MiB free) |
| [C](C-components.csv) | [warmup](C-warmup-hbm.csv) | 200 | 190.421 | 32543 | 30758 | 19744 | 16 | [C-warmup.mp4](https://raw.githubusercontent.com/HAAZZZEEEE/vllm-omni/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/ref-coast-2.mp4) |
| [C](C-components.csv) | [full1](C-full1-hbm.csv) | 200 | 1817.024 | 32753 | 31841 | 19936 | 16 | [C-full1.mp4](C-full1.mp4) |
| [C](C-components.csv) | [full2](C-full2-hbm.csv) | 200 | 1840.026 | 32749 | 31841 | 19937 | 16 | [C-full1.mp4](C-full1.mp4) |
| [D](D-components.csv) | [warmup](D-warmup-hbm.csv) | 200 | 192.515 | 26419 | 21259 | 19729 | 16 | [C-warmup.mp4](https://raw.githubusercontent.com/HAAZZZEEEE/vllm-omni/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/ref-coast-2.mp4) |
| [D](D-components.csv) | [full1](D-full1-hbm.csv) | 200 | 1827.544 | 26651 | 23031 | 19681 | 16 | [C-full1.mp4](C-full1.mp4) |
| [D](D-components.csv) | [full2](D-full2-hbm.csv) | 200 | 1824.420 | 26653 | 22344 | 19681 | 16 | [C-full1.mp4](C-full1.mp4) |
| [A5](A5-components.csv) | [warmup](A5-warmup-hbm.csv) | 200 | 102.587 | 22512 | 21942 | 24745 | 0 | [A5-warmup.mp4](A5-warmup.mp4) |
| [A5](A5-components.csv) | [full1](A5-full1-hbm.csv) | 200 | 321.381 | 22763 | 22291 | 24607 | 0 | [A5-full1.mp4](A5-full1.mp4) |
| [A5](A5-components.csv) | [full2](A5-full2-hbm.csv) | 200 | 320.690 | 22765 | 22293 | 24609 | 0 | [A5-full1.mp4](A5-full1.mp4) |
| [B5](B5-components.csv) | [warmup](B5-warmup-hbm.csv) | 200 | 106.800 | 16297 | 11842 | 24138 | 0 | [A5-warmup.mp4](A5-warmup.mp4) |
| [B5](B5-components.csv) | [full1](B5-full1-hbm.csv) | 200 | 320.342 | 16568 | 12812 | 24469 | 0 | [A5-full1.mp4](A5-full1.mp4) |
| [B5](B5-components.csv) | [full2](B5-full2-hbm.csv) | 200 | 319.725 | 16571 | 12794 | 24471 | 0 | [A5-full1.mp4](A5-full1.mp4) |

Device columns show maximum sampled whole-die HBM in MiB in the specified window. A dash marks an unreached stage or an empty sampling window. P logged a handoff attempt before its SHM put failed. It did not run denoising. The release count is the number of distinct DiT workers with a completion event. Warmup took two steps. Both full requests ran 50 steps. The 15 s failure in A and B occurs in the video VAE tile gather. The 5 s pair only tests the shorter workload.

| MP4 | AAC | Frames | FPS | Video s | Audio s | End delta ms | SHA-256 prefix |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [C-warmup.mp4](https://raw.githubusercontent.com/HAAZZZEEEE/vllm-omni/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/ref-coast-2.mp4) | [C-warmup.m4a](https://raw.githubusercontent.com/HAAZZZEEEE/vllm-omni/ecfdaa3ed82ceb008f92ef6484f4fa310bf739f1/ref-coast-2.m4a) | 362 | 24 | 15.083333 | 15.075 | 8.333 | ce208dd64d2c |
| [C-full1.mp4](C-full1.mp4) | [C-full1.m4a](C-full1.m4a) | 362 | 24 | 15.083333 | 15.075 | 8.333 | 5d25db971e9d |
| [A5-warmup.mp4](A5-warmup.mp4) | [A5-warmup.m4a](A5-warmup.m4a) | 124 | 24 | 5.166667 | 5.175 | -8.333 | 453f5c5e01f3 |
| [A5-full1.mp4](A5-full1.mp4) | [A5-full1.m4a](A5-full1.m4a) | 124 | 24 | 5.166667 | 5.175 | -8.333 | cc742d5b6bd0 |

[series.json](series.json) provides stage and allocator summaries, including two-sample medians and ranges for successful full requests. [review-revision.json](review-revision.json) connects the device test revisions to the rebased review commit. The device comparison uses the original baseline. The updated review base includes #12735, changes to the latent-edit handoff, graph cleanup and IPC. These measurements should not be read as a new device run on that base.

## Reading the records

[results.json](results.json) holds the per-request records, environment, overrides, event traces, process allocator readings and media checks. [sources.json](sources.json) pins the commits, merge bases, applied patch digests and clean file digests. Applied patches were generated with Git diff from each merge base. We independently reapplied them and verified all 11 tracked runtime files against the test copies before instrumentation. The tested branch tip was 41050b12c. The five-file production patch from the reviewed head is byte-for-byte identical to the one used for the experiment. The full source trees differ. The additional head in sources.json identifies a test-only follow-up.

- Each HBM CSV contains one row per physical die per sample. Times are relative to the request start. The host polled npu-smi info with a two-second sleep between queries. The actual median period per service is in the records. Device memory includes other processes on the same die. Stage process columns come from matching process IDs to workers on that die. A blank means the process had no sample. These observed maxima can miss short spikes.
- The component CSV shows the allocator counters in bytes and the device of a representative parameter in each module at method boundaries. Its clock starts at the warmup request. Negative times are startup. Peak counters retain the worker's own reset boundaries. The worker_peak events are the per-request allocated and reserved peaks reported by the runner, in GiB. Values from separate workers must not be added and called a device peak.
- Stage windows start at the client request, the encoder handoff and the decode handoff. The last ends at client completion. They include scheduling and transfer time. Stage 0 sends to Stage 1 through shared memory in A through D. Stage 2 receives latent tensors in its decoder inputs. Only the first edge uses that SHM connector.
- In the 15-second set we recorded direct VAE load and offload events for encoding and audio decoding. Video decoding uses a part proxy. The 15-second records show its device at decoder entry and exit. The short set also instruments the part-level video transfers on both sides. The observation hooks were identical within each comparison. A hook's exit event runs even if the method throws.
- Each distinct MP4 is stored once by SHA-256. Each M4A is its AAC stream copied without re-encoding. The records map every successful request to these files. We decoded both streams with FFmpeg using error-on-decode-failure, counted frames, checked all presentation timestamps and compared the decoded YUV420p and signed 16-bit PCM hashes. The alignment check requires absolute start and end deltas below one video frame, adjacent presentation timestamps within 2 microseconds of nominal intervals, and nonzero audio. This checks timestamp alignment. It cannot establish semantic lip sync.
- The comparison targets output parity at fixed input and seed. [compare.json](compare.json) records comparisons for available pairs and repeats. The raw MP4 and M4A hashes identify the files across platforms. Compare decoded PCM hashes within the same FFmpeg build and platform. Platform-specific rounding can change them. Any unequal streams are reported with full-frame SSIM, PSNR and PCM signal-to-noise ratio as applicable. There is no cross-platform accuracy threshold or inference-speed claim.

## Reproduction

Use one A3 Lite host with 16 dies of 32 GiB each, a shared memory limit of 128 GiB in the container and one immutable MiniMax-H3 Ref2VA snapshot for every run. The configuration uses eager execution, TP8 text and vision encoding on dies 0–7, patch-parallel video and leader-only audio encoding, an INT8 DiT on all 16 dies (Ulysses 8, ring 1, all-gather 2) and tile-parallel VAE decode on 8–15 with patch parallel size 8. Batch and concurrency are 1. The Stage 0 budget of 0.375 and disabled prefix caching are explicit runtime overrides. The checkpoint identifier in results.json hashes a sorted map of relative filenames, sizes and SHA-256 hashes of the safetensors headers or full JSON and model metadata files. The weights were local. An upstream checkpoint revision and full tensor-data checksum were unavailable.

Run from a clone of vllm-project/vllm-omni that contains the pinned base and PR revisions. Use a fresh directory outside the clone for each group. The commands apply only production files. They use the reviewed diff for #11618 so the earlier local test commit is unnecessary. We verified that this reproduces the pre-instrumentation digests of all 11 tracked files in every group. The original whole-patch digests in sources.json also include tests and can differ.

~~~bash
set -euo pipefail
base=a25233251b48ae41a9f417cfe911042d63460711
shm=ea61b6fd4db741151d0d43b7e531bc8bff33f8e4
residency=cc52b26c0ad9e789b53deb2fab85c85b74e8bf6b
review_base=66df569897c161d8ac8d23fdcdbef1edf3a60605
cache=ff6fd00a37a8f5ac2750a489c06f06c0d711a5aa
arm=D
tree=$(mktemp -d)
git archive "$base" | tar -x -C "$tree"
apply_change() {
  git diff --binary "${2:-$base}...$1" -- vllm_omni | git -C "$tree" apply -
}
case "$arm" in A|B|C|D|A5|B5) apply_change "$shm" ;; P) true ;; *) exit 2 ;; esac
case "$arm" in B|D|B5) apply_change "$residency" "$review_base" ;; esac
case "$arm" in C|D) apply_change "$cache" ;; esac
~~~

Use the matching vLLM 0.35.0 environment listed in results.json. Set MODEL to the checkpoint root containing the Ref2VA directory. Run from the selected tree with that directory first on PYTHONPATH. The experiment also used the supplied [logging settings](runner-logging.json) to capture per-worker cache release events. Set RECORDS to the absolute path of this evidence directory. The following are reproduction commands for the serving path. They omit the read-only device probes used to produce the CSVs.

~~~bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
cd "$tree"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=80000 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True MINDIE_SD_FA_TYPE=ascend_laser_attention
export HCCL_NPU_SOCKET_PORT_RANGE=auto MPLBACKEND=Agg MIMALLOC_PURGE_DELAY=0
export VLLM_LOGGING_LEVEL=DEBUG VLLM_NO_USAGE_STATS=1
export VLLM_LOGGING_CONFIG_PATH="$RECORDS/runner-logging.json"
export ASCEND_WORK_PATH=$(mktemp -d)
overrides=$(python -c 'import json,sys
print(json.dumps(json.load(open(sys.argv[1]))["groups"][sys.argv[2]]["overrides"]))' "$RECORDS/results.json" "$arm")
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 19438 --task-type ref2va \
  --deploy-config vllm_omni/deploy/minimax_h3_disaggregated_16card_agkv2.yaml \
  --stage-overrides "$overrides" --stage-init-timeout 1800 --init-timeout 1800
~~~

In a second shell set arm to the same value, and use a directory containing both reference inputs. Wait for a healthy service. Send one 2-step request followed by two consecutive 50-step requests to that process group. Stop the group at a failed warmup. P is the cold-start control only.

~~~bash
set -euo pipefail
url=http://127.0.0.1:19438
curl --noproxy '*' -fsS "$url/health"
served=$(curl --noproxy '*' -fsS "$url/v1/models" | python -c 'import json,sys
print(json.load(sys.stdin)["data"][0]["id"])')
duration=15
ref=coast-input.mp4
case "$arm" in A5|B5) duration=5; ref=coast-5.mp4 ;; esac
prompt='Use the reference clip as the visual and audio reference. Continue the scene with the same subject, camera style, and ambient sound.'
for sample in warmup full1 full2; do
  steps=50
  if [ "$sample" = warmup ]; then steps=2; fi
  name="$arm-$sample"
  result=$(curl --noproxy '*' --max-time 7500 -sS -o "$name.response" -D "$name.headers" \
    -w '%{http_code} %{time_total}' --form-string "model=$served" --form-string "prompt=$prompt" \
    --form-string "aspect_ratio=16:9" --form-string "fps=24" --form-string "num_inference_steps=$steps" \
    --form-string "seed=2101" --form-string "flow_shift=12.0" --form-string "audio_flow_shift=3.0" \
    --form-string "extra_params={\"task\":\"ref2va\",\"duration\":$duration.0,\"preencode_mp4\":true}" \
    --form-string "short_edge=768" -F "input_references=@$ref;type=video/mp4" "$url/v1/videos/sync")
  echo "$name $result"
  if [ "${result%% *}" != 200 ]; then break; fi
  mv "$name.response" "$name.mp4"
  ffmpeg -v error -xerror -nostdin -i "$name.mp4" -map 0:v -map 0:a -f null -
  if [ "$arm" = P ]; then break; fi
done
~~~
