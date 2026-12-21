; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_q_norm_quant_2_12(ptr addrspace(6) %0) #0 {
  br label %2

2:                                                ; preds = %aivscope.latch, %1
  %3 = phi i64 [ %37, %aivscope.latch ], [ 0, %1 ]
  %4 = icmp slt i64 %3, 1
  br i1 %4, label %5, label %38

5:                                                ; preds = %2
  %6 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %7 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 5)
  %9 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %7, float 0x3EB0C6F7A0000000, <256 x i1> %8)
  %10 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %6, i32 1)
  %11 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.500000e+00, <256 x i1> %6, i32 1)
  %12 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2139095040, <256 x i1> %6, i32 1)
  %13 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e-01, <256 x i1> %6, i32 1)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %6, i32 1)
  %15 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %6, i32 1)
  %16 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %10, <64 x float> %9, <256 x i1> %8)
  %17 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %9, float -5.000000e-01, <256 x i1> %8)
  %18 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %9, float -1.000000e+00, <256 x i1> %8)
  %19 = bitcast <64 x float> %9 to <64 x i32>
  %20 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %19, <64 x i32> %12, <256 x i1> %6)
  %21 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %19, <64 x i32> %14, <256 x i1> %6)
  %22 = bitcast <64 x i32> %12 to <64 x float>
  %23 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %16, <256 x i1> %8)
  %24 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %10, <64 x float> %18, <64 x float> %16, <256 x i1> %8)
  %25 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %20, <256 x i1> %8, <256 x i1> %6)
  %26 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %21, <256 x i1> %8, <256 x i1> %6)
  %27 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %17, <64 x float> %23, <256 x i1> %8)
  %28 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %11, <64 x float> %27, <64 x float> %23, <256 x i1> %8)
  %29 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %23, <64 x float> %28, <256 x i1> %8)
  %30 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %29, float -1.000000e+00, <256 x i1> %8)
  %31 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %16, <64 x float> %30, <64 x float> %29, <256 x i1> %8)
  %32 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %24, <64 x float> %9, <64 x float> %31, <256 x i1> %8)
  %33 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %32, <64 x float> %29, <256 x i1> %8)
  %34 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %29, <64 x float> %33, <64 x float> %13, <256 x i1> %8)
  %35 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %15, <64 x float> %34, <256 x i1> %25)
  %36 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %22, <64 x float> %35, <256 x i1> %26)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %36, ptr addrspace(6) %0, i32 0, i32 2, i32 0, <256 x i1> %6)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %5
  %37 = add i64 %3, 1
  br label %2, !llvm.loop !1

38:                                               ; preds = %2
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
