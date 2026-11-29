Update (upstream main 0c2d303 — DFlash2 + packed XMX prefill on Arc 140V):
  u/txlfxrd just landed DFlash2 (incoai/Inkling-2-Mini-DFlash2, ~265 MiB in memory after Q4 rounding at load) with an adaptive confidence policy (0/1/3/7 draft tokens based on live card timings + draft
  reuse & back-off), GPU Gumbel-max sampling, and striped check-attention on itstxl/arcangel main https://github.com/itstxl/arcangel — along with our packed XMX B-tile prefill + Lunar Lake 32 KB tile tuning
  (INK_GR=64, INK_XT=64).
  Re-tested on the same Lunar Lake Arc 140V (Core Ultra 7 258V, 32 GB UMA, Inkling-2-Mini-Uncensored-Q4_K_M, 4-bit KV, chunk=512), and DFlash2 is a huge step up over DSpark — especially on fresh code
  generation and at temperature=1.0:
  1. Greedy (temp=0.0, apples-to-apples vs DSpark K=3 in OP)

   Workload                         │                           Plain │               --spec-copy (K=3) │                Prior DSpark K=3 │                         DFlash2 │                  copy + DFlash2
  ──────────────────────────────────┼─────────────────────────────────┼─────────────────────────────────┼─────────────────────────────────┼─────────────────────────────────┼─────────────────────────────────
   Prose (effort=high, 256 tok)     │                     22.54 tok/s │                   23.48 (1.04x) │                   21.98 (0.97x) │                   26.97 (1.20x) │  27.28 tok/s (1.21x, 75.0% acc)
   Code Edit (effort=none, 512 tok) │                     20.79 tok/s │                   28.09 (1.35x) │                   22.76 (1.06x) │                   32.55 (1.57x) │  34.43 tok/s (1.66x, 90.9% acc)

  2. Sampled (temp=1.0, seed=42, GPU Gumbel-max)

   Workload                                       │                         Plain │                  --spec-copy │                      DFlash2 │               copy + DFlash2 │ Acceptance (copy+DFlash2)
  ────────────────────────────────────────────────┼───────────────────────────────┼──────────────────────────────┼──────────────────────────────┼──────────────────────────────┼──────────────────────────────
   Fresh Python Code (new_code, 512 tok)          │                   19.03 tok/s │                19.37 (1.02x) │                27.01 (1.42x) │          27.80 tok/s (1.46x) │ 79.5% (4.04 tok/step)
   Code Edit (code_edit, 512 tok)                 │                   18.65 tok/s │                27.85 (1.49x) │                30.47 (1.63x) │          34.82 tok/s (1.87x) │ 91.1% (6.39 tok/step)
   Explain + B-Tree (512 tok)                     │                   18.97 tok/s │                18.99 (1.00x) │                18.91 (1.00x) │          19.30 tok/s (1.02x) │ 57.9% (1.97 tok/step)
   Prose (effort=high, 256 tok)                   │                   19.57 tok/s │                20.16 (1.03x) │                20.67 (1.06x) │          18.99 tok/s (0.97x) │ 63.8% (1.96 tok/step)
   ~16k Context Depth (15.9k tok prompt, 256 out) │                   17.32 tok/s │                            — │                            — │          16.05 tok/s (0.93x) │ 49.5% (2.43 tok/step)

  Key Takeaways

  • Big real-world coding jump on 140V: Even on brand-new code with almost no prompt-copy matches, copy + DFlash2 jumps from 19.0 → 27.8 tok/s (1.46x) at temp=1.0, and hits 34.8 tok/s (1.87x) on code edits.
  • No prose regression: Because the selector skips low-confidence drafts based on measured card costs, open-ended temp=1.0 prose/explanations stay around ~1.0x instead of dropping to 0.63x like fixed K=7
  DSpark. At ~16k doc-heavy context depth it dipped slightly (16.05 vs 17.32 tok/s), and prefill had zero penalty (69.49 s vs 69.78 s on 15.9k tokens since tap injection skips chunks outside DFlash2's 2048-
  token window).
  • Prefill bonus from PR #7 (also now in main): Packed XMX B-tile staging + INK_GR=64, INK_XT=64 on lnl_m also bumped chunk=512 prefill from 226.7 → 297–302 tok/s on UD-Q4_K_M (+31%) and 325–328 tok/s on
  Uncensored-Q4_K_M.
  • 128k server launch (upstream main):
    python3 server/inkling_server.py \
      --model /path/to/Inkling-2-Mini-Uncensored-Q4_K_M.gguf \
      --assets /path/to/assets \
      --n-ctx 131072 --chunk 512 --kv-bits 4 --stash-ram-gb 2 \
      --spec-copy --spec-dflash2 /path/to/dflash2
  (DFlash2 drafter: 265 MiB, loads at 128k context in ~19 s once cached.)