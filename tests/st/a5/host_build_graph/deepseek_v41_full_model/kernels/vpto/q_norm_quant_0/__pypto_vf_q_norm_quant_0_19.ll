; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vldsx2.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcgmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmuls.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmin.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vmul.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3>, <256 x float8e4m3>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_q_norm_quant_0_19(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i32, ptr addrspace(6) %0, i64 30784
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 36096
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %108, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %109

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = getelementptr i32, ptr addrspace(6) %3, i64 0
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 5)
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %14 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %8, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %10, i16 3, <256 x i1> %8)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %8, i32 1)
  %19 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %9, i16 2, <256 x i1> %8)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %9, <64 x i32> %15, <256 x i1> %8)
  %22 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %21, i16 4, <256 x i1> %8)
  %23 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %22, i32 8, <256 x i1> %8)
  %24 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  br label %25

25:                                               ; preds = %104, %7
  %26 = phi i16 [ %106, %104 ], [ 0, %7 ]
  %27 = phi ptr addrspace(6) [ %105, %104 ], [ %11, %7 ]
  %28 = icmp slt i16 %26, 16
  br i1 %28, label %29, label %107

29:                                               ; preds = %25
  %30 = sext i16 %26 to i64
  %31 = mul i64 %30, 1280
  %32 = mul i64 %30, 320
  br label %33

33:                                               ; preds = %37, %29
  %34 = phi i16 [ %103, %37 ], [ 0, %29 ]
  %35 = phi <64 x i32> [ %102, %37 ], [ %20, %29 ]
  %36 = icmp slt i16 %34, 5
  br i1 %36, label %37, label %104

37:                                               ; preds = %33
  %38 = sext i16 %34 to i64
  %39 = mul i64 %38, 256
  %40 = add i64 %31, %39
  %41 = mul i64 %40, 2
  %42 = getelementptr i8, ptr addrspace(6) %0, i64 %41
  %43 = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vldsx2.v128bf16(ptr addrspace(6) %42, i32 0, i32 12, i32 0)
  %44 = extractvalue { <128 x bfloat>, <128 x bfloat> } %43, 0
  %45 = extractvalue { <128 x bfloat>, <128 x bfloat> } %43, 1
  %46 = trunc i64 %38 to i32
  %47 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %46, <256 x i1> %8, i32 1)
  %48 = mul i64 %38, 64
  %49 = add i64 %32, %48
  %50 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %44, <256 x i1> %14, i32 0)
  %51 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %44, <256 x i1> %14, i32 1)
  %52 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %45, <256 x i1> %14, i32 0)
  %53 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %45, <256 x i1> %14, i32 1)
  %54 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %50, <256 x i1> %8)
  %55 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %52, <256 x i1> %8)
  %56 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %51, <256 x i1> %8)
  %57 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %54, <64 x float> %55, <256 x i1> %8)
  %58 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %53, <256 x i1> %8)
  %59 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %57, <64 x float> %56, <256 x i1> %8)
  %60 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %59, <64 x float> %58, <256 x i1> %8)
  %61 = call <64 x float> @llvm.hivm.vcgmax.s.x.v64f32(<64 x float> %60, <256 x i1> %8)
  %62 = bitcast <64 x float> %61 to <64 x i32>
  %63 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %62, i16 23, <256 x i1> %12)
  %64 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %63, i32 -8, <256 x i1> %12)
  %65 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %64, <64 x i32> %17, <256 x i1> %12)
  %66 = call <64 x i32> @llvm.hivm.vmuls.s.x.v64i32(<64 x i32> %65, i32 -1, <256 x i1> %12)
  %67 = call <64 x i32> @llvm.hivm.vmin.s.x.v64i32(<64 x i32> %65, <64 x i32> %18, <256 x i1> %12)
  %68 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %65, <64 x i32> %16)
  %69 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %66, i32 254, <256 x i1> %12)
  %70 = call <64 x i32> @llvm.hivm.vmul.s.x.v64i32(<64 x i32> %69, <64 x i32> %67, <256 x i1> %12)
  %71 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %68, <64 x i32> %23)
  %72 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %68, <64 x i32> %22)
  %73 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %70, i16 23, <256 x i1> %12)
  %74 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %71, i16 8, <256 x i1> %8)
  %75 = bitcast <64 x i32> %73 to <64 x float>
  %76 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %73, <64 x i32> %16)
  %77 = bitcast <64 x i32> %76 to <64 x float>
  %78 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %72, <64 x i32> %74, <256 x i1> %8)
  %79 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %50, <64 x float> %77, <256 x i1> %8)
  %80 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %52, <64 x float> %77, <256 x i1> %8)
  %81 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %51, <64 x float> %77, <256 x i1> %8)
  %82 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %53, <64 x float> %77, <256 x i1> %8)
  %83 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %79, float -4.480000e+02, <256 x i1> %8)
  %84 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %80, float -4.480000e+02, <256 x i1> %8)
  %85 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %81, float -4.480000e+02, <256 x i1> %8)
  %86 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %82, float -4.480000e+02, <256 x i1> %8)
  %87 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %83, float 4.480000e+02, <256 x i1> %8)
  %88 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %84, float 4.480000e+02, <256 x i1> %8)
  %89 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %85, float 4.480000e+02, <256 x i1> %8)
  %90 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %86, float 4.480000e+02, <256 x i1> %8)
  %91 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %87, <256 x i1> %8, i32 0, i32 0, i32 0)
  %92 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %88, <256 x i1> %8, i32 0, i32 0, i32 1)
  %93 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %89, <256 x i1> %8, i32 0, i32 0, i32 2)
  %94 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %90, <256 x i1> %8, i32 0, i32 0, i32 3)
  %95 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %91, <256 x float8e4m3> %92, <256 x i1> %24)
  %96 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %95, <256 x float8e4m3> %93, <256 x i1> %24)
  %97 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %96, <256 x float8e4m3> %94, <256 x i1> %24)
  %98 = bitcast <256 x float8e4m3> %97 to <64 x i32>
  %99 = mul i64 %49, 4
  %100 = getelementptr i8, ptr addrspace(6) %2, i64 %99
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %98, ptr addrspace(6) %100, i32 0, i32 2, i32 0, <256 x i1> %8)
  %101 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %19, <64 x i32> %47, <256 x i1> %8)
  %102 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %78, <64 x i32> %35, <256 x i1> %101)
  %103 = add i16 %34, 1
  br label %33

104:                                              ; preds = %33
  %105 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %35, ptr addrspace(6) %27, i32 128, i32 2, i32 1, <256 x i1> %13)
  %106 = add i16 %26, 1
  br label %25

107:                                              ; preds = %25
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %107
  %108 = add i64 %5, 1
  br label %4, !llvm.loop !1

109:                                              ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
