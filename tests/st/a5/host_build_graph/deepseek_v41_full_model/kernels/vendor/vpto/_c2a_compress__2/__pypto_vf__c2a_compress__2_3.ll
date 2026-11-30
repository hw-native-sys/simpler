; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16>, i32)

declare <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

define void @__pypto_vf__c2a_compress__2_3(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 7808
  %3 = getelementptr float, ptr addrspace(6) %0, i64 1024
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1536
  %5 = getelementptr i8, ptr addrspace(6) %0, i64 2048
  %6 = getelementptr bfloat, ptr addrspace(6) %0, i64 4096
  br label %7

7:                                                ; preds = %aivscope.latch, %1
  %8 = phi i64 [ %111, %aivscope.latch ], [ 0, %1 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %112

10:                                               ; preds = %7
  %11 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %2, i32 896, i32 14, i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %14 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %15 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %16 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %11, <256 x i1> %12, i32 0)
  %17 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %3, <64 x i32> %14, <256 x i1> %13)
  %18 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %4, <64 x i32> %14, <256 x i1> %13)
  %19 = call { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float> %16, <64 x float> %16)
  %20 = extractvalue { <64 x float>, <64 x float> } %19, 0
  %21 = extractvalue { <64 x float>, <64 x float> } %19, 1
  %22 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %20, <64 x float> %17, <256 x i1> %13)
  %23 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %20, <64 x float> %18, <256 x i1> %13)
  %24 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %21, <64 x float> %18, <256 x i1> %13)
  %25 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %21, <64 x float> %17, <256 x i1> %13)
  %26 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %22, <64 x float> %24, <256 x i1> %13)
  %27 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %23, <64 x float> %25, <256 x i1> %13)
  %28 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %26, <64 x float> %27)
  %29 = extractvalue { <64 x float>, <64 x float> } %28, 0
  %30 = extractvalue { <64 x float>, <64 x float> } %28, 1
  %31 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %29, <256 x i1> %15, i32 0, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %31, ptr addrspace(6) %2, i32 896, i32 7, i32 0, <256 x i1> %15)
  call void @llvm.hivm.mem.bar.vst.vld()
  %32 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %33 = getelementptr bfloat, ptr addrspace(6) %2, i64 0
  %34 = getelementptr float, ptr addrspace(6) %0, i64 0
  %35 = getelementptr i8, ptr addrspace(6) %5, i64 0
  %36 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32767, <256 x i1> %12, i32 1)
  %37 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %38 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %15, i32 1)
  %39 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e-01, <256 x i1> %15, i32 1)
  %40 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %15, i32 1)
  %41 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 7.500000e-01, <256 x i1> %15, i32 1)
  %42 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %15, i32 1)
  %43 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.250000e+00, <256 x i1> %15, i32 1)
  %44 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %15, i32 1)
  %45 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.750000e+00, <256 x i1> %15, i32 1)
  %46 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %15, i32 1)
  %47 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e+00, <256 x i1> %15, i32 1)
  %48 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 5, <256 x i1> %15, i32 1)
  %49 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 3.500000e+00, <256 x i1> %15, i32 1)
  %50 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 6, <256 x i1> %15, i32 1)
  %51 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %32, i16 5, <256 x i1> %12)
  %52 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e+00, <256 x i1> %15, i32 1)
  %53 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %15, i32 1)
  %54 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 8, <256 x i1> %15, i32 1)
  br label %55

55:                                               ; preds = %61, %10
  %56 = phi i16 [ %106, %61 ], [ 0, %10 ]
  %57 = phi ptr addrspace(6) [ %64, %61 ], [ %33, %10 ]
  %58 = phi ptr addrspace(6) [ %79, %61 ], [ %34, %10 ]
  %59 = phi ptr addrspace(6) [ %105, %61 ], [ %35, %10 ]
  %60 = icmp slt i16 %56, 8
  br i1 %60, label %61, label %107

61:                                               ; preds = %55
  %62 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %57, i32 128, i32 0, i32 1)
  %63 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %62, 0
  %64 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %62, 1
  %65 = bitcast <128 x bfloat> %63 to <128 x i16>
  %66 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %65, <128 x i16> %36, <256 x i1> %37)
  %67 = call <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16> %65, i32 0)
  %68 = call <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16> %66, <256 x i1> %37)
  %69 = bitcast <64 x i32> %67 to <128 x bfloat>
  %70 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %69, <256 x i1> %12, i32 0)
  %71 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %68, <128 x i16> %51)
  %72 = bitcast <128 x i16> %71 to <128 x bfloat>
  %73 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %72, <256 x i1> %12, i32 0)
  %74 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %73, float 0x3FC5555560000000, <256 x i1> %15)
  %75 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %74, float 0x3F60000000000000, <256 x i1> %15)
  %76 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %75, <256 x i1> %15, i32 0, i32 0, i32 0)
  %77 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %76, <256 x i1> %12, i32 0)
  %78 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %70, <64 x float> %77, <256 x i1> %15)
  %79 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %77, ptr addrspace(6) %58, i32 256, i32 2, i32 1, <256 x i1> %15)
  %80 = bitcast <64 x float> %78 to <64 x i32>
  %81 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %78, <256 x i1> %15)
  %82 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %80, i16 28, <256 x i1> %15)
  %83 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %82, <64 x i32> %54, <256 x i1> %15)
  %84 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %39, <256 x i1> %15)
  %85 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %40, <64 x i32> %38, <256 x i1> %84)
  %86 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %41, <256 x i1> %15)
  %87 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %42, <64 x i32> %85, <256 x i1> %86)
  %88 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %43, <256 x i1> %15)
  %89 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %44, <64 x i32> %87, <256 x i1> %88)
  %90 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %45, <256 x i1> %15)
  %91 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %46, <64 x i32> %89, <256 x i1> %90)
  %92 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %47, <256 x i1> %15)
  %93 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %48, <64 x i32> %91, <256 x i1> %92)
  %94 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %49, <256 x i1> %15)
  %95 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %50, <64 x i32> %93, <256 x i1> %94)
  %96 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %81, <64 x float> %52, <256 x i1> %15)
  %97 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %53, <64 x i32> %95, <256 x i1> %96)
  %98 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %97, <64 x i32> %83, <256 x i1> %15)
  %99 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %98, <64 x i32> %98)
  %100 = extractvalue { <64 x i32>, <64 x i32> } %99, 0
  %101 = extractvalue { <64 x i32>, <64 x i32> } %99, 1
  %102 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %101, i16 4, <256 x i1> %13)
  %103 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %100, <64 x i32> %102, <256 x i1> %13)
  %104 = bitcast <64 x i32> %103 to <256 x i8>
  %105 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v256i8(<256 x i8> %104, ptr addrspace(6) %59, i32 32, i32 12, i32 1, <256 x i1> %13)
  %106 = add i16 %56, 1
  br label %55

107:                                              ; preds = %55
  call void @llvm.hivm.mem.bar.vst.vld()
  %108 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %14, i16 4, <256 x i1> %15)
  %109 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %108, <256 x i1> %13)
  %110 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %109, <256 x i1> %15, i32 0, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %110, ptr addrspace(6) %6, i32 0, i32 7, i32 0, <256 x i1> %13)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %107
  %111 = add i64 %8, 1
  br label %7, !llvm.loop !1

112:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
