; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_norm_rope_publish__3_37(ptr addrspace(6) %0, i64 %1) #0 {
  br label %3

3:                                                ; preds = %aivscope.latch, %2
  %4 = phi i64 [ %45, %aivscope.latch ], [ 0, %2 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %46

6:                                                ; preds = %3
  %7 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %8 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2139095040, <256 x i1> %7, i32 1)
  %9 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %7, i32 1)
  %10 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.500000e+00, <256 x i1> %7, i32 1)
  %11 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e-01, <256 x i1> %7, i32 1)
  %12 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %7, i32 1)
  %13 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %7, i32 1)
  %14 = bitcast <64 x i32> %8 to <64 x float>
  br label %15

15:                                               ; preds = %18, %6
  %16 = phi i64 [ %43, %18 ], [ 0, %6 ]
  %17 = icmp slt i64 %16, %1
  br i1 %17, label %18, label %44

18:                                               ; preds = %15
  %19 = mul i64 %16, 64
  %20 = mul i64 %19, 4
  %21 = getelementptr i8, ptr addrspace(6) %0, i64 %20
  %22 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %21, i32 0, i32 0, i32 0)
  %23 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %9, <64 x float> %22, <256 x i1> %7)
  %24 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %22, float -5.000000e-01, <256 x i1> %7)
  %25 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %22, float -1.000000e+00, <256 x i1> %7)
  %26 = bitcast <64 x float> %22 to <64 x i32>
  %27 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %26, <64 x i32> %8, <256 x i1> %7)
  %28 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %26, <64 x i32> %12, <256 x i1> %7)
  %29 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %23, <256 x i1> %7)
  %30 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %9, <64 x float> %25, <64 x float> %23, <256 x i1> %7)
  %31 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %24, <64 x float> %29, <256 x i1> %7)
  %32 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %10, <64 x float> %31, <64 x float> %29, <256 x i1> %7)
  %33 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %29, <64 x float> %32, <256 x i1> %7)
  %34 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %33, float -1.000000e+00, <256 x i1> %7)
  %35 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %23, <64 x float> %34, <64 x float> %33, <256 x i1> %7)
  %36 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %30, <64 x float> %22, <64 x float> %35, <256 x i1> %7)
  %37 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %36, <64 x float> %33, <256 x i1> %7)
  %38 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %33, <64 x float> %37, <64 x float> %11, <256 x i1> %7)
  %39 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %13, <64 x float> %38, <256 x i1> %27)
  %40 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %14, <64 x float> %39, <256 x i1> %28)
  %41 = mul i64 %19, 4
  %42 = getelementptr i8, ptr addrspace(6) %0, i64 %41
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %40, ptr addrspace(6) %42, i32 0, i32 2, i32 0, <256 x i1> %7)
  call void @llvm.hivm.mem.bar.vv.all()
  %43 = add i64 %16, 1
  br label %15

44:                                               ; preds = %15
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %44
  %45 = add i64 %4, 1
  br label %3, !llvm.loop !1

46:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
