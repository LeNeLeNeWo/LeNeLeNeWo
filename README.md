### Zhaoxu Yang (杨朝旭)

M.S. student in Software Engineering at **East China Normal University** (`2025–2028`) and Algorithm Intern (AI Infra) at **Tencent IEG** (`2026.06–Present`). B.Eng. in Software Engineering (Rank `1/114`, recommended M.S. admission, **ACM-ICPC Silver Medalist**).

Focus areas: LLM / VLM inference systems (`SGLang`, `vLLM`), Prefill-Decode disaggregation & multi-tier KV caching (`Mooncake`, RoCE RDMA), speculative decoding (`DSpark`), CUDA C++ / Triton kernel optimization, and heterogeneous accelerator deployment (`NVIDIA H20`, `Kunlun P800`, `Hygon BW1000`).

#### Experience & Highlights
- **Tencent IEG · Algorithm Intern (AI Infra)** (`2026.06–Present`, *Tencent IEG Product Service Award*)
  - **104-GPU (`13×8 H20`) LLM Inference Platform**: Deployed a `26`-instance (`TP=4`, `SM90 W4A8 MoE` + `FP8 KV Cache`, `−46%` single-replica weight memory vs. `Kunlun P800 W8A8`) `SGLang + sgl-router + Mooncake` `12P : 14D` disaggregated cluster (`~20k QPM`, `~75%` cluster-wide / `~85%` in-game prefix hit rate via ZMQ `RadixCache` routing); tuned host `NUMA` (`~50 GB/s` PCIe H2D) and `2MB HugePages` (`~45 GB/s` 400Gbps RoCE v2), calibrated H20 `DSpark` dynamic verification thresholds across fast/slow decode pools (`~3,900 tok/s` per `TP=4` instance, `TPOT P99 16–19 ms`, `TTFT P99 ~300 ms`, `<1 s` mean E2E), and enabled peak-overflow fallback plus lossless `50%` off-peak scale-down for RL Rollout.
  - **Multimodal VLM Training, Pruning & CUDA Kernel Fusion**: Fine-tuned `InternVL3.5-8B` on `4×H20` (`DeepSpeed ZeRO-2`, length-bucketed greedy packing + `FlashAttention-2 varlen`, peak memory `~86 GB → 55 GB`, `+47%` throughput via `nsys`-guided DataLoader tuning); designed a training-free visual token pruning method with a persistent fused CUDA C++ selector kernel (`~18 ms → ~1.8 ms` on H20 via shared-memory iteration & coalesced access; first-author **CVPR 2027** submission, deployed on `Hygon BW1000` with `+22%` throughput and `−54%` per-request KV memory).
- **Honors & Algorithms** — **ACM-ICPC Invitational Silver Medal**, National Undergraduate Mathematical Modeling Second Prize, Undergraduate Rank `1/114` (GPA `4.11/5.0`).

#### Selected Upstream Contributions & Code
- [**sgl-project/sglang#54712**](https://github.com/sgl-project/sglang/pull/54712) *(Merged)* — Fix `TP=4` whole-block intermediate shard validation for `gpt-oss` MXFP4 MoE and route `SM90` `auto` mode to Marlin W4A16 (`1.24×–1.28×` small-batch decode speedup on `4×H20`).
- [**cupy/cupy#10525**](https://github.com/cupy/cupy/pull/10525) *(Merged)* — Fix weak Python scalar promotion and cache key isolation in `cupy._core.new_fusion`.
- [**NVIDIA/TensorRT-LLM#23285**](https://github.com/NVIDIA/TensorRT-LLM/pull/23285) & [**NVIDIA/warp#2498**](https://github.com/NVIDIA/warp/pull/2498) *(Approved)* — Isolate MMLU sampling RNG state in TensorRT-LLM and fix adjoint codegen parameter naming collisions in NVIDIA Warp.
- [**radix-kv-scheduler**](https://github.com/LeNeLeNeWo/radix-kv-scheduler) — Compact C++17 / CUDA / Python implementation of page-aligned Radix prefix KV allocation, BF16 paged KV scatter & fused RMSNorm-RoPE kernels, and chunked-prefill / P-D disaggregation scheduling.

Contact: `51285902017@stu.ecnu.edu.cn`
