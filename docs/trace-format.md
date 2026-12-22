# Trace format (version 0)

One JSON object. Ids are strings with a level prefix, and every reference is
checked by `ml_compiler_map.validate`.

| Prefix | Object |
|---|---|
| `py:<file>:<line>` | a Python source line that produces a value |
| `fx:<name>` | Dynamo FX node |
| `aten:<name>` | post-grad ATen node |
| `ind:<op>` | Inductor operation (a scheduler node such as `op4`) |
| `grp:<name>` | Inductor fusion group (`op1_op2_op4_op5`; singletons too) |
| `buf:<name>` | Inductor buffer |
| `k:<name>` | kernel: generated (`cpp`) or a library call (`extern`) |

```
{
  "schema": "ml-compiler-map-trace", "version": 0,
  "meta": { created, tool, torch, python, platform, machine, device, cpu_capability,
            threads, blas, compiler, compile{backend,mode,dynamic,grad}, inputs[],
            capture_config{the Inductor settings a capture changes}, max_abs_diff_vs_eager,
            hooks{name: "installed" | "skipped: ..."}, warnings[] },
  "python": {
    "files":  [ {path, text} ],
    "values": [ {id, file, line, code, kind: "input"|"computed", fx[], tensor} ]
  },
  "graphs": [ {                       // one per Dynamo graph (more than one = graph break)
    "fx":   { code, lines{lineNo: [ids]}, nodes[] },
    "aten": { code, lines, nodes[] },
    "notes": [ how ATen graph inputs were linked to FX ],
    "inductor": {
      text, lines,                    // Inductor's own debug_str per group, as in ir_post_fusion.txt
      groups:  [ {id, name, type, members[ind ids], text_lines[start,end]} ],
      ops:     [ {id, name, group, type, ir, origins[aten ids], origin_node (aten id | null),
                  computes[aten ids], is_reduction, is_extern,
                  outputs[buf ids], extern_kernel?, iteration?} ],
      buffers: [ {id, name, producer, shape, stride, dtype, layout, removed,
                  storage: "allocated" | "reuses bufN" | "removed" | "not allocated in call()",
                  alloc_line?} ],
      removed_buffers: [names]
    },
    "kernels": {
      code, lines,                    // output_code.py and its line -> [kernel / buffer ids]
      kernels: [ {id, name, kind: "cpp"|"triton"|"extern", groups[], ops[], call_lines[],
                  provenance_handle? "name:N" (Inductor's debug handle for this call),
                  // generated kernels only:
                  def_lines[start,end], entry_function, source, source_first_line,
                  source_lines{line: [ind ids that wrote it]},
                  // library calls only:
                  library,
                  inductor_comment? {source_nodes[], original_aten[]},
                  // GPU: the GPU work this call launched; for a library call, launched_by names the
                  // op the profiler linked it to (aten::addmm), by correlation id
                  launched?[], launched_by?, launch_note? } ],
      launches?: [every GPU event of one torch.profiler run, in start order],   // GPU only
      unclaimed_launches?: [launches no call accounts for],
      launch_source?: "torch.profiler: ..."
    },
    "inductor_provenance": { Inductor's own mapping: preToPost, postToPre, *CodeToPost, ... },
    "provenance_check": { status: "agree" | "differ" | "not available: ...",
                          fx_to_aten {compared, differences[]},
                          kernel_to_aten {compared, differences[], kernels_without_handle[]} },
    "machine": {
      kernels: [ {kernel, status, binary, compile_command, format: "ELF"|"Mach-O",
                  symbolizer: "llvm-symbolizer"|"addr2line"|"none",
                  attribution: "debug line info in the loaded library" (or "...library's .dSYM")
                             | "debug line info from a rebuild of the same command, checked ..."
                             | "none: <why>",
                  rebuild_check? {functions_compared, mismatches[], matches_loaded_library},
                  line_info_coverage, source_offset_in_cpp,
                  functions: [ {name, symbol, role: "kernel"|"helper",
                                identified_by?: "symbol"|"line info"|"symbol and line info",
                                instructions, by_kind} ],
                  asm: [ {fn, rows: [ {a: addr, t: text, line: kernel source line | null,
                                       kind: "kernel"|"header"|"glue"|"unknown", from?} ]} ],
                  by_line {line: instructions}, external_calls[], other_functions[],
                  totals {kernel_functions, helper_functions, attributed_to_kernel_lines,
                          other_functions} } ]
    }
  } ]
}
```

GPU machine entries have `kind: "triton"` or `kind: "cuda"` instead of the CPU fields:

```
{kernel, kind: "triton", status,
 compile {hash, chosen: how the compile that ran was identified, num_warps, num_stages, num_ctas, shared, target},
 kernel_file, registers_per_thread, layouts[ {name, kind, spec} ],     // from TTGIR (#blocked = ...)
 stages { ttir | ttgir | llir | ptx | sass:
          {status, unit: "operations"|"instructions", text, count, attributed,
           lines {stage line: kernel source line}, by_line {kernel source line: count},
           opcodes? {kernel source line: {opcode: count}} } } }       // sass only

{kernel, kind: "cuda", status, source {path, text}, nvcc_flags[], not_saved, registers_per_thread,
 stages { ptx | sass: same shape plus file (the kept file read), lines pointing into the .cu source } }
```

Device metadata on GPU: `device: "cuda"`, `gpu`, `compute_capability`, `sm_count`, `cuda`, `triton`.

## What the fields mean

- `fx`/`aten` `nodes[]`: `{id, name, op, target, tensor{shape, stride, dtype,
  device} | [..] for tuples, inputs[], users[], source{file, line, code},
  module{path, type}?, original_aten?, from_node[[names]]?, from_fx[]?
  (ATen only), python? (FX only)}`.
- `origins` are Inductor's own record of which ATen nodes produced an
  operation. Inductor sometimes lists upstream nodes too: for example, a
  library matmul whose input was a fused GELU lists the GELU nodes. The trace
  keeps that as recorded.
- `origin_node` is the ATen node whose output an op's buffer equals exactly,
  when Inductor knows it. `computes` is what the viewer links: a library call
  computes exactly its `origin_node`, and a generated op computes all its
  `origins` (it inlined them).
- `provenance_check` compares our FX → ATen and kernel → ATen links with
  Inductor's own provenance mapping (provenance tracking is switched on during
  a capture; it adds comment lines to the wrapper and nothing to the kernels).
  `differ` fails validation.
- `source_lines` come from the code-generation hook: a line belongs to an
  operation if that exact text was written while the operation was being
  generated. Lines with identical text written by two operations list both.
  Braces and loop headers belong to no operation.
- Machine `kind`: `kernel` means the outermost inlined frame is a line of the
  kernel source, `glue` a line of the Python binding Inductor appends, and
  `header` a library header with no kernel line above it (out-of-line
  helpers). `unknown` means no line info.
- Kernel functions are the `extern "C"` entry function named in the kernel
  source plus the pieces the compiler splits off it (`kernel._omp_fn.0`,
  `kernel.cold`, `kernel.omp_outlined`), found by symbol, plus any function
  with instructions on a kernel line. Without a symbolizer they are still
  found and counted, and `attribution` starts with `none:`.
- A rebuild is used for attribution only if every kernel and helper function
  has the same instruction count in the loaded library; a check that compared
  no functions is a failure.
- `helper` functions are reached from kernel functions by a call or jump
  inside the same library. `external_calls` are targets outside it, such as
  OpenMP, Sleef and the C++ runtime.
