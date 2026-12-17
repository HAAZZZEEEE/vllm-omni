#!/usr/bin/env bash
# Supply MODEL and USP (4 or 8). Run in the selected checkout with the environment described in the PR.
set -euo pipefail
export PYTHONPATH="$PWD:${PYTHONPATH:-}" VLLM_OMNI_PACKED_QKV=0 OMP_NUM_THREADS=4
export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_NPU_SOCKET_PORT_RANGE=auto HCCL_ALGO='allgather:sole{level0=mesh}'
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1500
unset MINDIE_SD_FA_TYPE
case "${USP:?}" in
  4) export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3; widths='[2,10,2]';;
  8) export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7; widths='[1,5,1]';;
  *) exit 2;;
esac
case "${1:?base, off, wide, edge or client}" in
  base|off) args=(--ulysses-overlap-chunks 7);;
  wide|edge)
    if [[ $1 == edge ]];then [[ "$USP" == 4 ]];widths='[1,12,1]';fi
    args=(--ulysses-overlap-chunks 3 --additional-config "{\"ulysses_overlap_head_splits\":$widths}");;
  client)
    for rep in a b;do
      for steps in 2 50;do
        file="$rep-$steps.mp4"
        curl --noproxy '*' -fsS --max-time 1020 -o "$file" -w '%{http_code} %{time_total} %{size_download}\n' \
          -F model=MiniMax-H3 -F 'prompt=A red sailboat glides across a quiet mountain lake at sunrise. Gentle wind and water are heard.' \
          -F width=1344 -F height=768 -F fps=24 -F seconds=5 -F num_inference_steps="$steps" -F seed=3101 -F flow_shift=12.0 \
          --form-string 'extra_params={"task":"t2va","audio_flow_shift":3.0,"aspect_ratio":"16:9"}' http://127.0.0.1:29713/v1/videos/sync
        ffmpeg -nostdin -v error -xerror -i "$file" -map 0:v:0 -map 0:a:0 -f null -
        ffprobe -v error -count_frames -show_streams -of json "$file" >"$file.json"
        sha256sum "$file"
        if [[ ${2:-} == edge ]]; then exit 0; fi
      done
    done
    exit;;
  *) exit 2;;
esac
vllm serve "${MODEL:?}" --omni --host 127.0.0.1 --port 29713 --served-model-name MiniMax-H3 --trust-remote-code --task-type t2va \
  --dtype bfloat16 --num-gpus "$USP" --usp "$USP" --ulysses-mode strict --ring 1 --tensor-parallel-size 1 --text-encoder-tp-size 4 \
  --max-num-seqs 1 --enforce-eager --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 1 \
  --diffusion-attention-config '{"default":{"backend":"FLASH_ATTN"}}' --diffusion-offload-config '{"mode":"module","components":["text_encoder"]}' "${args[@]}"
