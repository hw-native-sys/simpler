; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <256 x i1> @llvm.hivm.pxor.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_norm_rope_publish__3_4(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 2048
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 9408
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %88, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %89

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 1)
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %12 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 63, <256 x i1> %8, i32 1)
  %14 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %9, <256 x i1> %8)
  br label %15

15:                                               ; preds = %85, %7
  %16 = phi i16 [ %86, %85 ], [ 0, %7 ]
  %17 = phi <64 x i32> [ %25, %85 ], [ %12, %7 ]
  %18 = icmp slt i16 %16, 8
  br i1 %18, label %19, label %87

19:                                               ; preds = %15
  %20 = sext i16 %16 to i64
  %21 = mul i64 %20, 512
  %22 = mul i64 %20, 8
  br label %23

23:                                               ; preds = %27, %19
  %24 = phi i16 [ %84, %27 ], [ 0, %19 ]
  %25 = phi <64 x i32> [ %83, %27 ], [ %17, %19 ]
  %26 = icmp slt i16 %24, 8
  br i1 %26, label %27, label %85

27:                                               ; preds = %23
  %28 = sext i16 %24 to i64
  %29 = mul i64 %28, 64
  %30 = add i64 %21, %29
  %31 = mul i64 %30, 2
  %32 = getelementptr i8, ptr addrspace(6) %2, i64 %31
  %33 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %32, i32 0, i32 14, i32 0)
  %34 = add i64 %22, %28
  %35 = trunc i64 %34 to i32
  %36 = icmp sgt i32 %35, 0
  %37 = select i1 %36, i32 %35, i32 0
  %38 = icmp ult i32 %37, 64
  %39 = select i1 %38, i32 %37, i32 64
  %40 = add i64 %34, 1
  %41 = trunc i64 %40 to i32
  %42 = icmp sgt i32 %41, 0
  %43 = select i1 %42, i32 %41, i32 0
  %44 = icmp ult i32 %43, 64
  %45 = select i1 %44, i32 %43, i32 64
  %46 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %33, <256 x i1> %11, i32 0)
  %47 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %46, <256 x i1> %8)
  %48 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %47, <256 x i1> %9)
  %49 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %47, <256 x i1> %14)
  %50 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %48, float 0x3F1A36E2E0000000, <256 x i1> %10)
  %51 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %49, float 0x3F1A36E2E0000000, <256 x i1> %10)
  %52 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %50, float 0x3F624924A0000000, <256 x i1> %10)
  %53 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %51, float 0x3F624924A0000000, <256 x i1> %10)
  %54 = bitcast <64 x float> %52 to <64 x i32>
  %55 = bitcast <64 x float> %53 to <64 x i32>
  %56 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %54, i32 8388607, <256 x i1> %10)
  %57 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %55, i32 8388607, <256 x i1> %10)
  %58 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %56, i16 23, <256 x i1> %10)
  %59 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %57, i16 23, <256 x i1> %10)
  %60 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %58, i16 23, <256 x i1> %10)
  %61 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %59, i16 23, <256 x i1> %10)
  %62 = bitcast <64 x i32> %60 to <64 x float>
  %63 = bitcast <64 x i32> %61 to <64 x float>
  %64 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %62, <256 x i1> %8, i32 1)
  %65 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %63, <256 x i1> %8, i32 1)
  %66 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %65, <64 x float> %64, <256 x i1> %14)
  %67 = bitcast <64 x float> %66 to <64 x i32>
  %68 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %46, <64 x float> %66, <256 x i1> %8)
  %69 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %67, <64 x i32> %13)
  %70 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %67, i16 16, <256 x i1> %8)
  %71 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %70, <64 x i32> %69, <256 x i1> %8)
  %72 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %68, <256 x i1> %8, i32 0, i32 0, i32 0)
  %73 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %71, <64 x i32> %12)
  %74 = bitcast <256 x float8e4m3> %72 to <256 x i8>
  %75 = getelementptr i8, ptr addrspace(6) %0, i64 %30
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %74, ptr addrspace(6) %75, i32 0, i32 12, i32 0, <256 x i1> %8)
  %76 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 %39)
  %77 = extractvalue { <256 x i1>, i32 } %76, 0
  %78 = extractvalue { <256 x i1>, i32 } %76, 1
  %79 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 %45)
  %80 = extractvalue { <256 x i1>, i32 } %79, 0
  %81 = extractvalue { <256 x i1>, i32 } %79, 1
  %82 = call <256 x i1> @llvm.hivm.pxor.z(<256 x i1> %77, <256 x i1> %80, <256 x i1> %8)
  %83 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %73, <64 x i32> %25, <256 x i1> %82)
  %84 = add i16 %24, 1
  br label %23

85:                                               ; preds = %23
  %86 = add i16 %16, 1
  br label %15

87:                                               ; preds = %15
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %17, ptr addrspace(6) %3, i32 0, i32 2, i32 0, <256 x i1> %8)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %87
  %88 = add i64 %5, 1
  br label %4, !llvm.loop !1

89:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
