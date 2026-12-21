# File map: Matrix-Game-4-mlx

What each module does. Moved out of `AGENTS.md` to keep it short; keep it in sync when adding or renaming a file.

```text
matrix_game_mlx/
  scenes.py                      # scene profiles (prompts, sink policy), model-loading parts only
  configs/                       # ancient-egypt.json, castle.json, racing.json (scene name and prompt)
  cli.py                         # `matrix-game-mlx` console script: render, download, verify, serve
  profiling.py                   # bounded opt-in per-chunk wall-clock profiling (ChunkTimer) of the online producer, `--profile-chunks`
  server/                        # online `serve` (upstream copies, macOS changes marked `# macOS port:` in app.py)
    app.py                       # aiohttp app, Runtime/Session, `main`; first_frame_timeout, Apple software renderer check
    game.py, racing.py           # native game IPC (CastleReferenceServer, CitySampleReferenceServer) and racing controls
    reference_input.py           # per-chunk reference preprocessing for the stream
    media_env.py                 # sidecar interpreter (gi + numpy + GStreamer) and serve.sh's environment defaults
    transport/                   # GStreamer/MediaMTX publisher sidecar (output, publisher, rtsp)
  web/                           # upstream browser client, byte-identical (mediamtx-reader.LICENSE ships via license-files)
  inference/
    offline.py                   # `render`: --input clip | --take recording -> rendered.mp4 + render.json; dynamic captions
    loader.py                    # ModelComponents: pack dir, pinned shared MG3 files (sha256), T5 -> DiT -> VAE
    loading.py                   # strict DiT build from the mlx-forge pack
    stream.py                    # CastleStream: sink priming, chunk push (1-2 denoising calls per preset + cache update)
    wrappers.py                  # WanDiffusionWrapper (flow -> x0 in float64), WanTextEncoder, WanVAE22Wrapper, KV caches
    decoder.py                   # incremental Wan VAE decoding with persistent causal features
    taehv.py                     # TAEHV encode/decode (realtime codec), float32-accumulating convs
    vae_graph.py                 # --vae-graph: StreamingVAEGraph (compiled steady TAEHV encode/decode, prime)
    text.py                      # CaptionEncoder (dynamic captions); --t5-runtime graph runs T5 as one compiled graph
    scheduler.py                 # flow-matching scheduler, bitwise torch.linspace sigma grid
    rollout.py                   # warp_steps, set_attention_window
    runtime.py                   # --dit-runtime ring-fused / apple / apple-fast (RUNTIME_SPECS: dtype, window): plan_cache (ring KV), to/from_linear, run_blocks, CastleRuntime (compiled steady graph, prime/clear, time-MLP memo), install_runtime
    rope_kernel.py               # GPU RoPE kernel (bf16 or fp16 output), bitwise equal to the float64 CPU path
    kernels.py                   # fused Metal block-glue kernels (bf16 ring-fused, fp16 apple*), bitwise equal to the native block pieces
    scopes.py                    # optional smeltr scopes (encode/denoise/clean_kv/decode in CastleStream.push); inert without smeltr
    preprocessing.py             # RGB crop/resize and tensor <-> uint8
    wan/modules/
      causal_model.py            # causal DiT, rolling KV cache, fixed-sink RoPE, float64 timestep MLP
      model.py                   # embeddings, float64 RoPE, norms, opmath SiLU/GELU, cross-attention
      attention.py               # MLX SDPA wrapper
      t5.py, tokenizers.py       # umT5-XXL encoder (from MG3-mlx)
      vae2_2.py                  # Wan 2.2 VAE (streaming encode/decode)
tests/
  conftest.py                    # upstream import, helpers, needs_weights / needs_fixtures markers
  test_*.py                      # module parity vs upstream torch (no weights needed unless marked)
  parity/gen_fixtures.py         # torch fixture generator (python -m tests.parity.gen_fixtures)
  parity/test_real_weights.py    # per-call, per-block and end-to-end real-weight parity
  parity/test_real_weights_variants.py  # prompt switch, TAEHV 2-step, Wan custom first-steps vs torch
  parity/test_real_weights_captions.py  # caption embeddings vs torch
  parity/test_real_weights_apple.py     # apple presets: a priori gates on the realtime fixtures, apple-fast == apple, fp16 safety
  parity/test_gen_fixtures.py    # generator helper checks
  test_cli_smoke.py              # needs_weights: realtime dynamic render through the CLI (peak < 30 GB)
  media.py                       # media_missing(), mediamtx_server(): MediaMTX for the online tests
  serve_process.py               # serve(args, runtime): the serve CLI as a child process, MemoryMonitor (footprint incl. Metal)
  measure_serve.py               # not collected: python3 -m tests.measure_serve, one measured online session (README "Measured rates"); --dit-runtime pass-through
  bench_dit.py                   # not collected: python3 -m tests.bench_dit, CastleStream per-stage timings, --dit-runtime, --json (README "Apple fast path")
  compare_runtimes.py            # not collected: python3 -m tests.compare_runtimes, free-running stream dump per runtime (meta: DiT dtype, window) + --compare (README "Free-running streams past the window", "Apple presets"); --perturb-frame baseline
  test_rope_kernel.py, test_kernels.py, test_runtime.py, test_runtime_plan.py  # ring-fused: bitwise RoPE/kernels vs native, ring planner, runtime vs native, compiled vs eager
  test_serve_app.py, test_display.py, test_media_environment.py  # serve app, display and media environment (fakes, no model)
  test_online_games.py           # needs_castle_game/needs_racing_server: game IPC handshakes, stream-vs-serial frame equality
  test_transport.py              # needs_media: real sidecar and MediaMTX
  test_serve_e2e.py              # real serve sessions over HTTP/ws (reference, realtime, dynamic, quality, disconnect)
  test_browser_upstream.py       # needs_playwright: upstream tests/browser/*.cjs unmodified
  racing_game.py                 # helpers: locate/build-check/run the upstream racing game, scripted take (env MG4_RESOURCES, MG4_RACING_TAKE)
  test_racing_game.py            # needs_racing_game: headless smoke of the built upstream game (free, race, pursuit)
  test_racing_take.py            # scripted take: input script, complete and finalizable, reproducible
  test_racing_take_render.py     # realtime and dynamic-caption renders of the take finalize; captions file matches the take (needs weights)
  data/racing_captions.jsonl     # hand-made 9-frame captions (3 records)
  data/racing/take_input_script.json  # scripted racing take inputs ({frame, key, down}; 720 frames at 48 FPS)
  data/racing/take_captions.jsonl     # offline captions for the racing take (181 records covering the 720 frames)
```
