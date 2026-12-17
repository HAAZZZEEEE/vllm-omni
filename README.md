# Generated MiniMax-H3 sample for vLLM-Omni #11825

The original 50-step T2VA response is in [generated.mp4](generated.mp4). It has H.264 video with 124 frames at 24 fps and AAC audio. See [request.json](request.json) for the prompt, settings and seed. Use the file for byte and track comparisons only.

SHA-256 `9cb9a27df08cf5bf64147297f0d071f21fced78c65803d57734f13ac245a3f7d`

## Checkouts and environment

- Base and merge base `ce6901b5a9cc07d130be2c989cec47e70b92d729` in vllm-project/vllm-omni.
- Candidate `3febb118986c0f726fed5b40f4cf371824da7185` in HAAZZZEEEE/vllm-omni.
- Ascend950DT, 96 GiB per device, one host. Devices 0–3 for USP4 and 0–7 for USP8. Driver 25.6.rc3.1, CANN 9.3.0.P253.
- `quay.io/ascend/vllm-omni:nightly-20261213-883c8dc-a5`, vLLM 0.35.0, torch 2.13.0+cpu, torch_npu 2.13.0.post1, MindIE-SD 3.3.4, diffusers 0.42.1. Each checkout's Python source took precedence over the image.
- The same local MiniMax-H3 model was mounted read-only for every service. The copy lacked a revision identifier. The SHA-256 values below cover configuration files only.

```text
5a587fe13b2371427415ac892463142683aefcd8d322e274a3a095eac37ac7d2  model_index.json
74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae  transformer/config.json
```

The file is from the four-rank base run with seven overlap chunks. Run `USP=4 MODEL=/path/to/MiniMax-H3 bash reproduce.sh base` from that checkout with the script available. Use `USP=4 bash reproduce.sh client` in another directory on the same host. The client writes the original responses and reports their hashes.

OpenAI Codex assisted with testing, tooling and documentation.
