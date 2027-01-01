// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-to-clc -verify-diagnostics=only-expected | FileCheck %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-to-clc -verify-diagnostics=only-expected | FileCheck %s --check-prefix=NO-CF
// NO-CF-NOT: {{(^|[^[:alnum:]_])cf\.}}
// NO-CF-NOT: scf.index_switch

// CHECK: #{{.*}} = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK: #{{.*}} = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @one_axis
  tt.func public @one_axis(%out: !tt.ptr<i32>) {
    // CHECK-COUNT-1: tt.get_program_id x
    %pid = tt.get_program_id x : i32
    // CHECK: scf.while
    // CHECK: scf.condition
    // CHECK: %[[RESPONSE:.*]] = ttng.clc_try_cancel_sync : tensor<2xi64, #[[REG_1CTA:[A-Za-z0-9_]+]]>
    // CHECK-NEXT: %[[MARKER:.*]] = ttg.local_alloc %[[RESPONSE]] {alignment = 16 : i32} : (tensor<2xi64, #[[REG_1CTA]]>) -> !ttg.memdesc<2xi64, #[[SHARED_1CTA:[A-Za-z0-9_]+]], {{.*}}, mutable>
    // CHECK: tt.get_num_programs x
    %num = tt.get_num_programs x : i32
    %value = arith.addi %pid, %num : i32
    %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    // CHECK: tt.store
    tt.store %ptr, %value : !tt.ptr<i32>
    // CHECK: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]] : !ttg.memdesc<2xi64, #[[SHARED_1CTA]], {{.*}}, mutable> -> i128
    // CHECK: ttng.clc_is_canceled %[[RAW]]
    // CHECK: scf.if
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK-COUNT-1: tt.return
    tt.return
  }
}

// -----

// CHECK: #{{.*}} = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = {{\[\[0\]\]}}}>
// CHECK: #{{.*}} = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = {{\[\[0\]\]}}}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @repeated_axis
  tt.func public @repeated_axis(%out: !tt.ptr<i32>) {
    // CHECK-COUNT-1: tt.get_program_id x
    %pid0 = tt.get_program_id x : i32
    // CHECK: ^bb0(%[[PID:.*]]: i32, %{{.*}}: i1):
    // CHECK: %[[RESPONSE_2CTA:.*]] = ttng.clc_try_cancel_sync : tensor<2xi64, #[[REG_2CTA:[A-Za-z0-9_]+]]>
    // CHECK-NEXT: %[[MARKER_2CTA:.*]] = ttg.local_alloc %[[RESPONSE_2CTA]] {alignment = 16 : i32} : (tensor<2xi64, #[[REG_2CTA]]>) -> !ttg.memdesc<2xi64, #[[SHARED_2CTA:[A-Za-z0-9_]+]], {{.*}}, mutable>
    %pid1 = tt.get_program_id x : i32
    // CHECK: arith.addi %[[PID]], %[[PID]]
    %sum = arith.addi %pid0, %pid1 : i32
    %ptr = tt.addptr %out, %pid0 : !tt.ptr<i32>, i32
    tt.store %ptr, %sum : !tt.ptr<i32>
    // CHECK: %[[RAW_2CTA:.*]] = ttng.clc_load_result %[[MARKER_2CTA]] : !ttg.memdesc<2xi64, #[[SHARED_2CTA]], {{.*}}, mutable> -> i128
    // CHECK-COUNT-1: ttng.clc_get_program_id {{.*}}, x
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @nested_xyz
  tt.func public @nested_xyz(%out: !tt.ptr<i32>, %cond: i1) {
    // CHECK-COUNT-1: tt.get_program_id x
    // CHECK-COUNT-1: tt.get_program_id y
    // CHECK-COUNT-1: tt.get_program_id z
    // CHECK: scf.while
    // CHECK: %[[RESPONSE:.*]] = ttng.clc_try_cancel_sync
    // CHECK-NEXT: %[[MARKER:.*]] = ttg.local_alloc %[[RESPONSE]] {alignment = 16 : i32}
    %pid_x = tt.get_program_id x : i32
    %ptr_x = tt.addptr %out, %pid_x : !tt.ptr<i32>, i32
    tt.store %ptr_x, %pid_x : !tt.ptr<i32>
    // CHECK: scf.if
    scf.if %cond {
      %pid_y = tt.get_program_id y : i32
      %ptr_y = tt.addptr %out, %pid_y : !tt.ptr<i32>, i32
      tt.store %ptr_y, %pid_y : !tt.ptr<i32>
    }
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: scf.for
    scf.for %i = %c0 to %c1 step %c1 {
      %pid_z = tt.get_program_id z : i32
      %ptr_z = tt.addptr %out, %pid_z : !tt.ptr<i32>, i32
      tt.store %ptr_z, %pid_z : !tt.ptr<i32>
    }
    // CHECK: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]]
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK: ttng.clc_get_program_id %[[RAW]], y
    // CHECK: ttng.clc_get_program_id %[[RAW]], z
    // CHECK: scf.yield {{.*}}, {{.*}}, {{.*}}, {{.*}} : i32, i32, i32, i1
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @marked_for
  tt.func public @marked_for(%out: !tt.ptr<i32>) {
    // CHECK: scf.while
    // CHECK: ttng.clc_try_cancel_sync
    // CHECK-NEXT: ttg.local_alloc
    %pid = tt.get_program_id x : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: scf.for
    // CHECK: } {tt.warp_specialize}
    scf.for %i = %c0 to %c1 step %c1 {
      %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
      tt.store %ptr, %pid : !tt.ptr<i32>
    } {tt.warp_specialize}
    // CHECK: ttng.clc_load_result
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @no_pid
  tt.func public @no_pid(%out: !tt.ptr<i32>) {
    // CHECK: scf.while
    // CHECK: ttng.clc_try_cancel_sync
    %c0 = arith.constant 0 : i32
    // CHECK: tt.store
    tt.store %out, %c0 : !tt.ptr<i32>
    // CHECK: ttng.clc_load_result
    // CHECK-NOT: scf.if
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @first_kernel
  tt.func public @first_kernel(%out: !tt.ptr<i32>) {
    // CHECK: scf.while
    // CHECK: ttng.clc_try_cancel_sync
    %pid = tt.get_program_id x : i32
    %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    tt.store %ptr, %pid : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: tt.func public @second_kernel
  tt.func public @second_kernel(%out: !tt.ptr<i32>) {
    // CHECK: scf.while
    // CHECK: ttng.clc_try_cancel_sync
    %pid = tt.get_program_id y : i32
    %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    tt.store %ptr, %pid : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  tt.func private @pid_helper() {
    // expected-error @+1 {{CLC conversion requires all tt.get_program_id operations to be in the root function of this kernel after inlining}}
    %pid = tt.get_program_id y : i32
    tt.return
  }

  tt.func public @residual_pid(%out: !tt.ptr<i32>) {
    %pid = tt.get_program_id x : i32
    %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    tt.store %ptr, %pid : !tt.ptr<i32>
    tt.return
  }
}

// -----
// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @inlined_early_return
  tt.func public @inlined_early_return(%x_ptr: !tt.ptr<i32>, %y_ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %n: i32) {
    // CHECK-COUNT-1: tt.get_program_id x
    // CHECK: scf.while
    // CHECK: ^bb0(%[[PID:.*]]: i32, %{{.*}}: i1):
    // CHECK: %[[RESP:.*]] = ttng.clc_try_cancel_sync
    // CHECK-NEXT: %[[MARKER:.*]] = ttg.local_alloc %[[RESP]]
    // CHECK: %[[PX:.*]] = tt.addptr %arg0, %[[PID]]
    // CHECK: %[[PY:.*]] = tt.addptr %arg1, %[[PID]]
    // CHECK: %[[X:.*]] = tt.load %[[PX]]
    // CHECK: %[[Y:.*]] = tt.load %[[PY]]
    // CHECK: %[[SUM_N:.*]] = arith.addi %arg3, %[[PID]]
    // CHECK: %[[C1:.*]] = arith.constant 1 : i32
    // CHECK: %[[COND:.*]] = arith.cmpi sgt, %[[SUM_N]], %[[C1]]
    // CHECK-NEXT: %[[RES:.*]] = scf.if %[[COND]] -> (i32) {
    // CHECK-NEXT: %[[ADD:.*]] = arith.addi %[[X]], %[[Y]]
    // CHECK-NEXT: scf.yield %[[ADD]] : i32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[SUB:.*]] = arith.subi %[[X]], %[[Y]]
    // CHECK-NEXT: scf.yield %[[SUB]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[POUT:.*]] = tt.addptr %arg2, %[[PID]]
    // CHECK-NEXT: tt.store %[[POUT]], %[[RES]]
    // CHECK-NEXT: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]]
    // CHECK-NEXT: %[[NEXT_ACTIVE:.*]] = ttng.clc_is_canceled %[[RAW]]
    // CHECK-NEXT: %[[NEXT_PID:.*]] = scf.if %[[NEXT_ACTIVE]] -> (i32) {
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK: } else {
    // CHECK-NEXT: scf.yield %[[PID]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[NEXT_PID]], %[[NEXT_ACTIVE]] : i32, i1
    // CHECK-NEXT: }
    // CHECK-NEXT: tt.return
    %pid = tt.get_program_id x : i32
    %px = tt.addptr %x_ptr, %pid : !tt.ptr<i32>, i32
    %py = tt.addptr %y_ptr, %pid : !tt.ptr<i32>, i32
    %x = tt.load %px : !tt.ptr<i32>
    %y = tt.load %py : !tt.ptr<i32>
    %sum_n = arith.addi %n, %pid : i32
    %c1 = arith.constant 1 : i32
    %cond = arith.cmpi sgt, %sum_n, %c1 : i32
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %add = arith.addi %x, %y : i32
    cf.br ^bb3(%add : i32)
  ^bb2:
    %sub = arith.subi %x, %y : i32
    cf.br ^bb3(%sub : i32)
  ^bb3(%res: i32):
    %pout = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    tt.store %pout, %res : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @direct_early_return
  tt.func public @direct_early_return(%x_ptr: !tt.ptr<i32>, %y_ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %cond: i1) {
    // CHECK-COUNT-1: tt.get_program_id x
    // CHECK: scf.while
    // CHECK: ^bb0(%[[PID:.*]]: i32, %{{.*}}: i1):
    // CHECK: %[[MARKER:.*]] = ttg.local_alloc
    // CHECK: %[[POUT:.*]] = tt.addptr %arg2, %[[PID]]
    // CHECK: %[[X:.*]] = tt.load
    // CHECK: %[[Y:.*]] = tt.load
    // CHECK-NEXT: scf.if %arg3 {
    // CHECK-NEXT: %[[ADD:.*]] = arith.addi %[[X]], %[[Y]]
    // CHECK-NEXT: tt.store %[[POUT]], %[[ADD]]
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[SUB:.*]] = arith.subi %[[X]], %[[Y]]
    // CHECK-NEXT: tt.store %[[POUT]], %[[SUB]]
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]]
    // CHECK-NEXT: %[[NEXT_ACTIVE:.*]] = ttng.clc_is_canceled %[[RAW]]
    // CHECK-NEXT: %[[NEXT_PID:.*]] = scf.if %[[NEXT_ACTIVE]] -> (i32) {
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK: } else {
    // CHECK-NEXT: scf.yield %[[PID]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[NEXT_PID]], %[[NEXT_ACTIVE]] : i32, i1
    // CHECK-NEXT: }
    // CHECK-NEXT: tt.return
    %pid = tt.get_program_id x : i32
    %px = tt.addptr %x_ptr, %pid : !tt.ptr<i32>, i32
    %py = tt.addptr %y_ptr, %pid : !tt.ptr<i32>, i32
    %pout = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    %x = tt.load %px : !tt.ptr<i32>
    %y = tt.load %py : !tt.ptr<i32>
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %add = arith.addi %x, %y : i32
    tt.store %pout, %add : !tt.ptr<i32>
    tt.return
  ^bb2:
    %sub = arith.subi %x, %y : i32
    tt.store %pout, %sub : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @cf_switch_and_unreachable
  tt.func public @cf_switch_and_unreachable(%out: !tt.ptr<i32>, %sel: i32) {
    // CHECK: scf.while
    // CHECK: ^bb0(%[[PID:.*]]: i32, %{{.*}}: i1):
    // CHECK: %[[MARKER:.*]] = ttg.local_alloc
    // CHECK: arith.constant 0 : i32
    // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
    // CHECK-NEXT: %[[COND0:.*]] = arith.cmpi eq, %arg1, %[[C0]]
    // CHECK-NEXT: %[[RES:.*]] = scf.if %[[COND0]] -> (i32) {
    // CHECK-NEXT: %[[C10:.*]] = arith.constant 10 : i32
    // CHECK-NEXT: %[[V0:.*]] = arith.addi %[[PID]], %[[C10]]
    // CHECK-NEXT: scf.yield %[[V0]] : i32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : i32
    // CHECK-NEXT: %[[COND1:.*]] = arith.cmpi eq, %arg1, %[[C1]]
    // CHECK-NEXT: %[[ELSE_RES:.*]] = scf.if %[[COND1]] -> (i32) {
    // CHECK-NEXT: %[[C20:.*]] = arith.constant 20 : i32
    // CHECK-NEXT: %[[V1:.*]] = arith.addi %[[PID]], %[[C20]]
    // CHECK-NEXT: scf.yield %[[V1]] : i32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: scf.yield %[[PID]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[ELSE_RES]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[PTR:.*]] = tt.addptr %arg0, %[[PID]]
    // CHECK-NEXT: tt.store %[[PTR]], %[[RES]]
    // CHECK-NEXT: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]]
    // CHECK-NEXT: %[[NEXT_ACTIVE:.*]] = ttng.clc_is_canceled %[[RAW]]
    // CHECK-NEXT: %[[NEXT_PID:.*]] = scf.if %[[NEXT_ACTIVE]] -> (i32) {
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK: } else {
    // CHECK-NEXT: scf.yield %[[PID]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[NEXT_PID]], %[[NEXT_ACTIVE]] : i32, i1
    // CHECK-NEXT: }
    // CHECK-NEXT: tt.return
    %pid = tt.get_program_id x : i32
    cf.switch %sel : i32, [
      default: ^bb_default,
      0: ^bb_case0,
      1: ^bb_case1
    ]
  ^bb_dead:
    %dead = arith.constant 99 : i32
    cf.br ^bb_join(%dead : i32)
  ^bb_case0:
    %c10 = arith.constant 10 : i32
    %v0 = arith.addi %pid, %c10 : i32
    cf.br ^bb_join(%v0 : i32)
  ^bb_case1:
    %c20 = arith.constant 20 : i32
    %v1 = arith.addi %pid, %c20 : i32
    cf.br ^bb_join(%v1 : i32)
  ^bb_default:
    cf.br ^bb_join(%pid : i32)
  ^bb_join(%val: i32):
    %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    tt.store %ptr, %val : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @void_cf_switch
  tt.func public @void_cf_switch(%out: !tt.ptr<i32>, %sel: i32) {
    // CHECK: scf.while
    // CHECK: ^bb0(%[[PID:.*]]: i32, %{{.*}}: i1):
    // CHECK: %[[MARKER:.*]] = ttg.local_alloc
    // CHECK: %[[PTR:.*]] = tt.addptr %arg0, %[[PID]]
    // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
    // CHECK-NEXT: %[[COND0:.*]] = arith.cmpi eq, %arg1, %[[C0]]
    // CHECK-NEXT: scf.if %[[COND0]] {
    // CHECK-NEXT: %[[C10:.*]] = arith.constant 10 : i32
    // CHECK-NEXT: tt.store %[[PTR]], %[[C10]]
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : i32
    // CHECK-NEXT: %[[COND1:.*]] = arith.cmpi eq, %arg1, %[[C1]]
    // CHECK-NEXT: scf.if %[[COND1]] {
    // CHECK-NEXT: %[[C20:.*]] = arith.constant 20 : i32
    // CHECK-NEXT: tt.store %[[PTR]], %[[C20]]
    // CHECK-NEXT: } else {
    // CHECK-NEXT: tt.store %[[PTR]], %[[PID]]
    // CHECK-NEXT: }
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]]
    // CHECK-NEXT: %[[NEXT_ACTIVE:.*]] = ttng.clc_is_canceled %[[RAW]]
    // CHECK-NEXT: %[[NEXT_PID:.*]] = scf.if %[[NEXT_ACTIVE]] -> (i32) {
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK: } else {
    // CHECK-NEXT: scf.yield %[[PID]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[NEXT_PID]], %[[NEXT_ACTIVE]] : i32, i1
    // CHECK-NEXT: }
    // CHECK-NEXT: tt.return
    %pid = tt.get_program_id x : i32
    %ptr = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    cf.switch %sel : i32, [
      default: ^bb_default,
      0: ^bb_case0,
      1: ^bb_case1
    ]
  ^bb_case0:
    %c10 = arith.constant 10 : i32
    tt.store %ptr, %c10 : !tt.ptr<i32>
    tt.return
  ^bb_case1:
    %c20 = arith.constant 20 : i32
    tt.store %ptr, %c20 : !tt.ptr<i32>
    tt.return
  ^bb_default:
    tt.store %ptr, %pid : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: tt.func public @nested_early_return_with_for
  tt.func public @nested_early_return_with_for(%x_ptr: !tt.ptr<i32>, %y_ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %n: i32) {
    // CHECK: scf.while
    // CHECK: ^bb0(%[[PID:.*]]: i32, %{{.*}}: i1):
    // CHECK: %[[MARKER:.*]] = ttg.local_alloc
    // CHECK: arith.constant 0 : i32
    // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : i32
    // CHECK-NEXT: %[[C1:.*]] = arith.constant 1 : i32
    // CHECK-NEXT: %[[C4:.*]] = arith.constant 4 : i32
    // CHECK-NEXT: %[[C10:.*]] = arith.constant 10 : i32
    // CHECK-NEXT: %[[PX:.*]] = tt.addptr %arg0, %[[PID]]
    // CHECK-NEXT: %[[PY:.*]] = tt.addptr %arg1, %[[PID]]
    // CHECK-NEXT: %[[X:.*]] = tt.load %[[PX]]
    // CHECK-NEXT: %[[Y:.*]] = tt.load %[[PY]]
    // CHECK-NEXT: %[[ACC:.*]] = scf.for %{{.*}} = %[[C0]] to %[[C4]] step %[[C1]] iter_args(%[[CUR:.*]] = %[[X]]) -> (i32)  : i32 {
    // CHECK-NEXT: %[[STEP:.*]] = arith.addi %[[CUR]], %[[Y]]
    // CHECK-NEXT: scf.yield %[[STEP]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[SUM_N:.*]] = arith.addi %arg3, %[[PID]]
    // CHECK-NEXT: %[[COND0:.*]] = arith.cmpi slt, %[[SUM_N]], %[[C0]]
    // CHECK-NEXT: %[[RES:.*]] = scf.if %[[COND0]] -> (i32) {
    // CHECK-NEXT: scf.yield %[[ACC]] : i32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[COND1:.*]] = arith.cmpi sgt, %[[SUM_N]], %[[C10]]
    // CHECK-NEXT: %[[INNER1:.*]] = scf.if %[[COND1]] -> (i32) {
    // CHECK-NEXT: %[[ADD:.*]] = arith.addi %[[ACC]], %[[Y]]
    // CHECK-NEXT: scf.yield %[[ADD]] : i32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[COND2:.*]] = arith.cmpi sgt, %[[SUM_N]], %[[C1]]
    // CHECK-NEXT: %[[INNER2:.*]] = scf.if %[[COND2]] -> (i32) {
    // CHECK-NEXT: %[[MUL:.*]] = arith.muli %[[ACC]], %[[Y]]
    // CHECK-NEXT: scf.yield %[[MUL]] : i32
    // CHECK-NEXT: } else {
    // CHECK-NEXT: %[[SUB:.*]] = arith.subi %[[ACC]], %[[Y]]
    // CHECK-NEXT: scf.yield %[[SUB]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[INNER2]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[INNER1]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: %[[POUT:.*]] = tt.addptr %arg2, %[[PID]]
    // CHECK-NEXT: tt.store %[[POUT]], %[[RES]]
    // CHECK-NEXT: %[[RAW:.*]] = ttng.clc_load_result %[[MARKER]]
    // CHECK-NEXT: %[[NEXT_ACTIVE:.*]] = ttng.clc_is_canceled %[[RAW]]
    // CHECK-NEXT: %[[NEXT_PID:.*]] = scf.if %[[NEXT_ACTIVE]] -> (i32) {
    // CHECK: ttng.clc_get_program_id %[[RAW]], x
    // CHECK: } else {
    // CHECK-NEXT: scf.yield %[[PID]] : i32
    // CHECK-NEXT: }
    // CHECK-NEXT: scf.yield %[[NEXT_PID]], %[[NEXT_ACTIVE]] : i32, i1
    // CHECK-NEXT: }
    // CHECK-NEXT: tt.return
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %c10 = arith.constant 10 : i32
    %pid = tt.get_program_id x : i32
    %px = tt.addptr %x_ptr, %pid : !tt.ptr<i32>, i32
    %py = tt.addptr %y_ptr, %pid : !tt.ptr<i32>, i32
    %x = tt.load %px : !tt.ptr<i32>
    %y = tt.load %py : !tt.ptr<i32>
    %acc = scf.for %i = %c0 to %c4 step %c1 iter_args(%cur = %x) -> (i32) : i32 {
      %next = arith.addi %cur, %y : i32
      scf.yield %next : i32
    }
    %sum_n = arith.addi %n, %pid : i32
    %cond0 = arith.cmpi slt, %sum_n, %c0 : i32
    cf.cond_br %cond0, ^bb6(%acc : i32), ^bb1
  ^bb1:
    %cond1 = arith.cmpi sgt, %sum_n, %c10 : i32
    cf.cond_br %cond1, ^bb2, ^bb3
  ^bb2:
    %add = arith.addi %acc, %y : i32
    cf.br ^bb6(%add : i32)
  ^bb3:
    %cond2 = arith.cmpi sgt, %sum_n, %c1 : i32
    cf.cond_br %cond2, ^bb4, ^bb5
  ^bb4:
    %mul = arith.muli %acc, %y : i32
    cf.br ^bb6(%mul : i32)
  ^bb5:
    %sub = arith.subi %acc, %y : i32
    cf.br ^bb6(%sub : i32)
  ^bb6(%res: i32):
    %pout = tt.addptr %out, %pid : !tt.ptr<i32>, i32
    tt.store %pout, %res : !tt.ptr<i32>
    tt.return
  }
}
