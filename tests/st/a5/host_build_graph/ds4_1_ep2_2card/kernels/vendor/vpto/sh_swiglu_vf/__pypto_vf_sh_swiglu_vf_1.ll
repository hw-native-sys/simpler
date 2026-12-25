; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_sh_swiglu_vf_1(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 2048
  %3 = getelementptr i8, ptr addrspace(6) %0, i64 8192
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 2560
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %123, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %124

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %11 = getelementptr bfloat, ptr addrspace(6) %0, i64 1024
  %12 = getelementptr bfloat, ptr addrspace(6) %0, i64 1088
  %13 = getelementptr bfloat, ptr addrspace(6) %2, i64 1024
  %14 = getelementptr bfloat, ptr addrspace(6) %2, i64 1088
  %15 = getelementptr i8, ptr addrspace(6) %3, i64 1024
  %16 = getelementptr i8, ptr addrspace(6) %3, i64 1088
  %17 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %18 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %9, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 32, <256 x i1> %9, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 254, <256 x i1> %9, i32 1)
  %22 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %10, <256 x i1> %9)
  br label %23

23:                                               ; preds = %33, %8
  %24 = phi i16 [ %121, %33 ], [ 0, %8 ]
  %25 = phi <64 x i32> [ %120, %33 ], [ %19, %8 ]
  %26 = phi ptr addrspace(6) [ %36, %33 ], [ %11, %8 ]
  %27 = phi ptr addrspace(6) [ %39, %33 ], [ %12, %8 ]
  %28 = phi ptr addrspace(6) [ %42, %33 ], [ %13, %8 ]
  %29 = phi ptr addrspace(6) [ %45, %33 ], [ %14, %8 ]
  %30 = phi ptr addrspace(6) [ %116, %33 ], [ %15, %8 ]
  %31 = phi ptr addrspace(6) [ %118, %33 ], [ %16, %8 ]
  %32 = icmp slt i16 %24, 8
  br i1 %32, label %33, label %122

33:                                               ; preds = %23
  %34 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %26, i32 256, i32 14, i32 1)
  %35 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %34, 0
  %36 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %34, 1
  %37 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %27, i32 256, i32 14, i32 1)
  %38 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %37, 0
  %39 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %37, 1
  %40 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %28, i32 256, i32 14, i32 1)
  %41 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %40, 0
  %42 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %40, 1
  %43 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %29, i32 256, i32 14, i32 1)
  %44 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %43, 0
  %45 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %43, 1
  %46 = sext i16 %24 to i64
  %47 = trunc i64 %46 to i32
  %48 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %47, <256 x i1> %9, i32 1)
  %49 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %35, <256 x i1> %18, i32 0)
  %50 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %38, <256 x i1> %18, i32 0)
  %51 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %41, <256 x i1> %18, i32 0)
  %52 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %44, <256 x i1> %18, i32 0)
  %53 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %49, float 1.000000e+01, <256 x i1> %9)
  %54 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %50, float 1.000000e+01, <256 x i1> %9)
  %55 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %51, float 1.000000e+01, <256 x i1> %9)
  %56 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %52, float 1.000000e+01, <256 x i1> %9)
  %57 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %53, float -1.000000e+00, <256 x i1> %9)
  %58 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %54, float -1.000000e+00, <256 x i1> %9)
  %59 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %55, float -1.000000e+01, <256 x i1> %9)
  %60 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %56, float -1.000000e+01, <256 x i1> %9)
  %61 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %57, <256 x i1> %9)
  %62 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %58, <256 x i1> %9)
  %63 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %61, float 1.000000e+00, <256 x i1> %9)
  %64 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %62, float 1.000000e+00, <256 x i1> %9)
  %65 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %53, <64 x float> %63, <256 x i1> %9)
  %66 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %54, <64 x float> %64, <256 x i1> %9)
  %67 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %59, <256 x i1> %9)
  %68 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %66, <64 x float> %60, <256 x i1> %9)
  %69 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %67, <256 x i1> %9)
  %70 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %68, <256 x i1> %9)
  %71 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %69, <256 x i1> %10)
  %72 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %69, <256 x i1> %22)
  %73 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %70, <256 x i1> %10)
  %74 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %70, <256 x i1> %22)
  %75 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %71, <256 x i1> %9, i32 1)
  %76 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %72, <256 x i1> %9, i32 1)
  %77 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %73, <256 x i1> %9, i32 1)
  %78 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %74, <256 x i1> %9, i32 1)
  %79 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %76, <64 x float> %75, <256 x i1> %22)
  %80 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %78, <64 x float> %77, <256 x i1> %22)
  %81 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %79, float 0x3F1A36E2E0000000, <256 x i1> %9)
  %82 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %80, float 0x3F1A36E2E0000000, <256 x i1> %9)
  %83 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %81, float 0x3F624924A0000000, <256 x i1> %9)
  %84 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %82, float 0x3F624924A0000000, <256 x i1> %9)
  %85 = bitcast <64 x float> %83 to <64 x i32>
  %86 = bitcast <64 x float> %84 to <64 x i32>
  %87 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %85, i32 8388607, <256 x i1> %9)
  %88 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %86, i32 8388607, <256 x i1> %9)
  %89 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %87, i16 23, <256 x i1> %9)
  %90 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %88, i16 23, <256 x i1> %9)
  %91 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %21, <64 x i32> %89, <256 x i1> %9)
  %92 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %21, <64 x i32> %90, <256 x i1> %9)
  %93 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %90, <64 x i32> %20)
  %94 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %90, <64 x i32> %19)
  %95 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %89, <64 x i32> %20)
  %96 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %89, <64 x i32> %19)
  %97 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %91, i16 23, <256 x i1> %9)
  %98 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %92, i16 23, <256 x i1> %9)
  %99 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %93, i16 8, <256 x i1> %9)
  %100 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %95, i16 8, <256 x i1> %9)
  %101 = bitcast <64 x i32> %97 to <64 x float>
  %102 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %67, <64 x float> %101, <256 x i1> %9)
  %103 = bitcast <64 x i32> %98 to <64 x float>
  %104 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %68, <64 x float> %103, <256 x i1> %9)
  %105 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %94, <64 x i32> %99, <256 x i1> %9)
  %106 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %96, <64 x i32> %100, <256 x i1> %9)
  %107 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %102, float -4.480000e+02, <256 x i1> %9)
  %108 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %104, float -4.480000e+02, <256 x i1> %9)
  %109 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %105, i16 16, <256 x i1> %9)
  %110 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %107, float 4.480000e+02, <256 x i1> %9)
  %111 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %108, float 4.480000e+02, <256 x i1> %9)
  %112 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %106, <64 x i32> %109, <256 x i1> %9)
  %113 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %110, <256 x i1> %9, i32 0, i32 1, i32 0)
  %114 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %111, <256 x i1> %9, i32 0, i32 1, i32 0)
  %115 = bitcast <256 x float8e4m3> %113 to <256 x i8>
  %116 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8> %115, ptr addrspace(6) %30, i32 128, i32 12, i32 1, <256 x i1> %9)
  %117 = bitcast <256 x float8e4m3> %114 to <256 x i8>
  %118 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8> %117, ptr addrspace(6) %31, i32 128, i32 12, i32 1, <256 x i1> %9)
  %119 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %17, <64 x i32> %48, <256 x i1> %9)
  %120 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %112, <64 x i32> %25, <256 x i1> %119)
  %121 = add i16 %24, 1
  br label %23

122:                                              ; preds = %23
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %25, ptr addrspace(6) %4, i32 256, i32 2, i32 0, <256 x i1> %9)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %122
  %123 = add i64 %6, 1
  br label %5, !llvm.loop !1

124:                                              ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
