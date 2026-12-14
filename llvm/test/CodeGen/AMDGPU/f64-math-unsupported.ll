; RUN: not llc -global-isel=0 -mtriple=amdgpu9.00 -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu9.00 -filetype=null %s 2>&1 | FileCheck %s

; AMDGPU has no f64 sin, cos or pow instruction and no libm to call, so these
; must be reported as unsupported. Previously f64 FSIN/FCOS/FPOW defaulted to
; Legal and reached instruction selection, crashing with "Cannot select"; under
; GlobalISel, sin and cos were lowered to a non-existent f64 v_sin/v_cos and
; crashed later still. GlobalISel now fails to legalize and falls back to
; SelectionDAG, which emits the diagnostics below.

; CHECK: error: no libcall available for fsin
define double @test_sin_f64(double %x) {
  %r = call double @llvm.sin.f64(double %x)
  ret double %r
}

; CHECK: error: no libcall available for fcos
define double @test_cos_f64(double %x) {
  %r = call double @llvm.cos.f64(double %x)
  ret double %r
}

; CHECK: error: no libcall available for fpow
define double @test_pow_f64(double %x, double %y) {
  %r = call double @llvm.pow.f64(double %x, double %y)
  ret double %r
}
