; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf_engram_gate_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 10240
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 30720
  %4 = getelementptr float, ptr addrspace(6) %0, i64 5120
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 35840
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %127, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %128

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = getelementptr float, ptr addrspace(6) %2, i64 0
  %12 = getelementptr bfloat, ptr addrspace(6) %3, i64 0
  %13 = getelementptr float, ptr addrspace(6) %4, i64 0
  %14 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %15 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %10, i32 1)
  br label %16

16:                                               ; preds = %25, %9
  %17 = phi i16 [ %43, %25 ], [ 0, %9 ]
  %18 = phi <64 x float> [ %42, %25 ], [ %15, %9 ]
  %19 = phi <64 x float> [ %41, %25 ], [ %15, %9 ]
  %20 = phi <64 x float> [ %40, %25 ], [ %15, %9 ]
  %21 = phi ptr addrspace(6) [ %28, %25 ], [ %11, %9 ]
  %22 = phi ptr addrspace(6) [ %31, %25 ], [ %12, %9 ]
  %23 = phi ptr addrspace(6) [ %34, %25 ], [ %13, %9 ]
  %24 = icmp slt i16 %17, 80
  br i1 %24, label %25, label %44

25:                                               ; preds = %16
  %26 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %21, i32 256, i32 0, i32 1)
  %27 = extractvalue { <64 x float>, ptr addrspace(6) } %26, 0
  %28 = extractvalue { <64 x float>, ptr addrspace(6) } %26, 1
  %29 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %22, i32 128, i32 14, i32 1)
  %30 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %29, 0
  %31 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %29, 1
  %32 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %23, i32 256, i32 0, i32 1)
  %33 = extractvalue { <64 x float>, ptr addrspace(6) } %32, 0
  %34 = extractvalue { <64 x float>, ptr addrspace(6) } %32, 1
  %35 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %30, <256 x i1> %14, i32 0)
  %36 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %27, <64 x float> %33, <256 x i1> %10)
  %37 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %27, <64 x float> %27, <256 x i1> %10)
  %38 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %36, <64 x float> %35, <256 x i1> %10)
  %39 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %35, <64 x float> %35, <256 x i1> %10)
  %40 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %20, <64 x float> %37, <256 x i1> %10)
  %41 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %19, <64 x float> %39, <256 x i1> %10)
  %42 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %18, <64 x float> %38, <256 x i1> %10)
  %43 = add i16 %17, 1
  br label %16

44:                                               ; preds = %16
  %45 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %20, <256 x i1> %10)
  %46 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %19, <256 x i1> %10)
  %47 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %10, i32 1)
  %48 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.500000e+00, <256 x i1> %10, i32 1)
  %49 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e-01, <256 x i1> %10, i32 1)
  %50 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2139095040, <256 x i1> %10, i32 1)
  %51 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %18, <256 x i1> %10)
  %52 = getelementptr bfloat, ptr addrspace(6) %5, i64 0
  %53 = getelementptr float, ptr addrspace(6) %0, i64 0
  %54 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %45, <256 x i1> %10, i32 1)
  %55 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %46, <256 x i1> %10, i32 1)
  %56 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %51, <256 x i1> %10, i32 1)
  %57 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %54, float 0x3F299999A0000000, <256 x i1> %10)
  %58 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %55, float 0x3F299999A0000000, <256 x i1> %10)
  %59 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %57, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %60 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %58, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %61 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %47, <64 x float> %59, <256 x i1> %10)
  %62 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %59, float -5.000000e-01, <256 x i1> %10)
  %63 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %47, <64 x float> %60, <256 x i1> %10)
  %64 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %60, float -5.000000e-01, <256 x i1> %10)
  %65 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %59, float -1.000000e+00, <256 x i1> %10)
  %66 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %60, float -1.000000e+00, <256 x i1> %10)
  %67 = bitcast <64 x float> %59 to <64 x i32>
  %68 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %67, <64 x i32> %50, <256 x i1> %10)
  %69 = bitcast <64 x float> %60 to <64 x i32>
  %70 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %69, <64 x i32> %50, <256 x i1> %10)
  %71 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %61, <256 x i1> %10)
  %72 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %47, <64 x float> %65, <64 x float> %61, <256 x i1> %10)
  %73 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %63, <256 x i1> %10)
  %74 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %47, <64 x float> %66, <64 x float> %63, <256 x i1> %10)
  %75 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %62, <64 x float> %71, <256 x i1> %10)
  %76 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %64, <64 x float> %73, <256 x i1> %10)
  %77 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %48, <64 x float> %75, <64 x float> %71, <256 x i1> %10)
  %78 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %48, <64 x float> %76, <64 x float> %73, <256 x i1> %10)
  %79 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %71, <64 x float> %77, <256 x i1> %10)
  %80 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %73, <64 x float> %78, <256 x i1> %10)
  %81 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %79, float -1.000000e+00, <256 x i1> %10)
  %82 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %80, float -1.000000e+00, <256 x i1> %10)
  %83 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %61, <64 x float> %81, <64 x float> %79, <256 x i1> %10)
  %84 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %63, <64 x float> %82, <64 x float> %80, <256 x i1> %10)
  %85 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %72, <64 x float> %59, <64 x float> %83, <256 x i1> %10)
  %86 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %74, <64 x float> %60, <64 x float> %84, <256 x i1> %10)
  %87 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %85, <64 x float> %79, <256 x i1> %10)
  %88 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %86, <64 x float> %80, <256 x i1> %10)
  %89 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %79, <64 x float> %87, <64 x float> %49, <256 x i1> %10)
  %90 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %80, <64 x float> %88, <64 x float> %49, <256 x i1> %10)
  %91 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %15, <64 x float> %89, <256 x i1> %68)
  %92 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %15, <64 x float> %90, <256 x i1> %70)
  %93 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %56, <64 x float> %91, <256 x i1> %10)
  %94 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %93, <64 x float> %92, <256 x i1> %10)
  %95 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %94, float 0x3F8C9F25C0000000, <256 x i1> %10)
  %96 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %95, <256 x i1> %10)
  %97 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %95, <64 x float> %15, <256 x i1> %10)
  %98 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %96, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %99 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %98, <256 x i1> %10)
  %100 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %99, float -1.000000e+00, <256 x i1> %10)
  %101 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %99, <64 x float> %100, <256 x i1> %97)
  %102 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %101, float -1.000000e+00, <256 x i1> %10)
  %103 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %102, <256 x i1> %10)
  %104 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %103, float 1.000000e+00, <256 x i1> %10)
  %105 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %47, <64 x float> %104, <256 x i1> %10)
  br label %106

106:                                              ; preds = %112, %44
  %107 = phi i16 [ %125, %112 ], [ 0, %44 ]
  %108 = phi ptr addrspace(6) [ %118, %112 ], [ %11, %44 ]
  %109 = phi ptr addrspace(6) [ %115, %112 ], [ %52, %44 ]
  %110 = phi ptr addrspace(6) [ %124, %112 ], [ %53, %44 ]
  %111 = icmp slt i16 %107, 80
  br i1 %111, label %112, label %126

112:                                              ; preds = %106
  %113 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %109, i32 128, i32 14, i32 1)
  %114 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %113, 0
  %115 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %113, 1
  %116 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %108, i32 256, i32 0, i32 1)
  %117 = extractvalue { <64 x float>, ptr addrspace(6) } %116, 0
  %118 = extractvalue { <64 x float>, ptr addrspace(6) } %116, 1
  %119 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %114, <256 x i1> %14, i32 0)
  %120 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %119, <64 x float> %105, <256 x i1> %10)
  %121 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %117, <64 x float> %120, <256 x i1> %10)
  %122 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %121, <256 x i1> %10, i32 0, i32 0, i32 0)
  %123 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %122, <256 x i1> %14, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  %124 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %123, ptr addrspace(6) %110, i32 256, i32 2, i32 1, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vst.vld()
  %125 = add i16 %107, 1
  br label %106

126:                                              ; preds = %106
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %126
  %127 = add i64 %7, 1
  br label %6, !llvm.loop !1

128:                                              ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
