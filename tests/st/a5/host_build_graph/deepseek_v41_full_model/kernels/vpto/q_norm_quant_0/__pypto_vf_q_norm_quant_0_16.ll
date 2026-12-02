; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_q_norm_quant_0_16(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 64
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %74, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %75

6:                                                ; preds = %3
  %7 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 6)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %7, i32 1)
  br label %11

11:                                               ; preds = %64, %6
  %12 = phi i16 [ %72, %64 ], [ 0, %6 ]
  %13 = phi <64 x float> [ %71, %64 ], [ %10, %6 ]
  %14 = icmp slt i16 %12, 16
  br i1 %14, label %15, label %73

15:                                               ; preds = %11
  %16 = sext i16 %12 to i64
  %17 = mul i64 %16, 1280
  br label %18

18:                                               ; preds = %22, %15
  %19 = phi i16 [ %42, %22 ], [ 0, %15 ]
  %20 = phi <64 x float> [ %41, %22 ], [ %10, %15 ]
  %21 = icmp slt i16 %19, 4
  br i1 %21, label %22, label %43

22:                                               ; preds = %18
  %23 = sext i16 %19 to i64
  %24 = mul i64 %23, 64
  %25 = add i64 %17, %24
  %26 = add i64 %25, 1024
  %27 = mul i64 %25, 4
  %28 = getelementptr i8, ptr addrspace(6) %2, i64 %27
  %29 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %28, i32 0, i32 0, i32 0)
  %30 = mul i64 %26, 4
  %31 = getelementptr i8, ptr addrspace(6) %2, i64 %30
  %32 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %31, i32 0, i32 0, i32 0)
  %33 = trunc i64 %23 to i32
  %34 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %33, <256 x i1> %7, i32 1)
  %35 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %29, <64 x float> %29, <256 x i1> %7)
  %36 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %32, <64 x float> %32, <256 x i1> %7)
  %37 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %9, <64 x i32> %34, <256 x i1> %7)
  %38 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %35, <64 x float> %36, <256 x i1> %7)
  %39 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %38, <256 x i1> %7)
  %40 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %39, <256 x i1> %7, i32 1)
  %41 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %40, <64 x float> %20, <256 x i1> %37)
  %42 = add i16 %19, 1
  br label %18

43:                                               ; preds = %18
  br label %44

44:                                               ; preds = %48, %43
  %45 = phi i16 [ %63, %48 ], [ 0, %43 ]
  %46 = phi <64 x float> [ %62, %48 ], [ %20, %43 ]
  %47 = icmp slt i16 %45, 12
  br i1 %47, label %48, label %64

48:                                               ; preds = %44
  %49 = sext i16 %45 to i64
  %50 = add i64 %49, 4
  %51 = mul i64 %50, 64
  %52 = add i64 %17, %51
  %53 = mul i64 %52, 4
  %54 = getelementptr i8, ptr addrspace(6) %2, i64 %53
  %55 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %54, i32 0, i32 0, i32 0)
  %56 = trunc i64 %50 to i32
  %57 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %56, <256 x i1> %7, i32 1)
  %58 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %55, <64 x float> %55, <256 x i1> %7)
  %59 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %9, <64 x i32> %57, <256 x i1> %7)
  %60 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %58, <256 x i1> %7)
  %61 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %60, <256 x i1> %7, i32 1)
  %62 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %61, <64 x float> %46, <256 x i1> %59)
  %63 = add i16 %45, 1
  br label %44

64:                                               ; preds = %44
  %65 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %46, <256 x i1> %8)
  %66 = trunc i64 %16 to i32
  %67 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %66, <256 x i1> %7, i32 1)
  %68 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %65, <256 x i1> %7, i32 1)
  %69 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %9, <64 x i32> %67, <256 x i1> %7)
  %70 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %68, float 0x3F499999A0000000, <256 x i1> %7)
  %71 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %70, <64 x float> %13, <256 x i1> %69)
  %72 = add i16 %12, 1
  br label %11

73:                                               ; preds = %11
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %13, ptr addrspace(6) %0, i32 0, i32 2, i32 0, <256 x i1> %7)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %73
  %74 = add i64 %4, 1
  br label %3, !llvm.loop !1

75:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
