; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_gate_select_compact_0_1(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i32, ptr addrspace(6) %0, i64 3456
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 6528
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1536
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %52, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %53

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %12 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %9, i32 1)
  %13 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %11, i16 3, <256 x i1> %10)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 6, <256 x i1> %9, i32 1)
  %15 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %11, <64 x i32> %12, <256 x i1> %10)
  %16 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %13, i32 16, <256 x i1> %10)
  %17 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %13, i32 384, <256 x i1> %10)
  %18 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %15, i32 2, <256 x i1> %10)
  %19 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v64i32(<64 x i32> %15, <64 x i32> %14, <256 x i1> %9)
  %20 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %16, <64 x i32> %18, <256 x i1> %10)
  %21 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %19, <256 x i1> %10, <256 x i1> %9)
  %22 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %20, i32 1, <256 x i1> %10)
  %23 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %2, <64 x i32> %22, <256 x i1> %10)
  %24 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %17, <64 x i32> %23, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %23, ptr addrspace(6) %3, i32 0, i32 2, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vst.vld()
  %25 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %9, i32 1)
  %26 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %9, i32 1)
  %27 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %9, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %9, i32 1)
  %29 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %9, i32 1)
  %30 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %24, <256 x i1> %21)
  %31 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %11, <64 x i32> %26, <256 x i1> %10)
  %32 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %11, <64 x i32> %27, <256 x i1> %10)
  %33 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %11, <64 x i32> %28, <256 x i1> %10)
  %34 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %30, <64 x float> %25, <256 x i1> %21)
  %35 = bitcast <64 x float> %34 to <64 x i32>
  %36 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %35, <64 x i32> %31)
  %37 = bitcast <64 x i32> %36 to <64 x float>
  %38 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %34, float 1.500000e+00, <256 x i1> %10)
  %39 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %34, <64 x float> %37, <256 x i1> %10)
  %40 = bitcast <64 x float> %39 to <64 x i32>
  %41 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %40, <64 x i32> %32)
  %42 = bitcast <64 x i32> %41 to <64 x float>
  %43 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %39, <64 x float> %42, <256 x i1> %10)
  %44 = bitcast <64 x float> %43 to <64 x i32>
  %45 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %44, <64 x i32> %33)
  %46 = bitcast <64 x i32> %45 to <64 x float>
  %47 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %43, <64 x float> %46, <256 x i1> %10)
  %48 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %47, <64 x float> %25, <256 x i1> %9)
  %49 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %48, <256 x i1> %10, <256 x i1> %9)
  %50 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %47, <64 x float> %29, <256 x i1> %49)
  %51 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %38, <64 x float> %50, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %51, ptr addrspace(6) %4, i32 0, i32 2, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %8
  %52 = add i64 %6, 1
  br label %5, !llvm.loop !1

53:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
