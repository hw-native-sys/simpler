; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, <32 x i8>)

declare void @llvm.hivm.vstas(<32 x i8>, ptr addrspace(6), i32, i32)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__c1a_compress_python_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 4352
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 2048
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 3328
  %6 = getelementptr float, ptr addrspace(6) %0, i64 1152
  br label %7

7:                                                ; preds = %aivscope.latch, %2
  %8 = phi i64 [ %127, %aivscope.latch ], [ 0, %2 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %128

10:                                               ; preds = %7
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %15 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 32)
  %16 = extractvalue { <256 x i1>, i32 } %15, 0
  %17 = extractvalue { <256 x i1>, i32 } %15, 1
  %18 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %12, i16 4, <256 x i1> %11)
  %19 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32767, <256 x i1> %13, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %11, i32 1)
  %21 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e-01, <256 x i1> %11, i32 1)
  %22 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %11, i32 1)
  %23 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 7.500000e-01, <256 x i1> %11, i32 1)
  %24 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %11, i32 1)
  %25 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.250000e+00, <256 x i1> %11, i32 1)
  %26 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %11, i32 1)
  %27 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.750000e+00, <256 x i1> %11, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %11, i32 1)
  %29 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 2.500000e+00, <256 x i1> %11, i32 1)
  %30 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 5, <256 x i1> %11, i32 1)
  %31 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 3.500000e+00, <256 x i1> %11, i32 1)
  %32 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 6, <256 x i1> %11, i32 1)
  %33 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 5.000000e+00, <256 x i1> %11, i32 1)
  %34 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %11, i32 1)
  %35 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 8, <256 x i1> %11, i32 1)
  br label %36

36:                                               ; preds = %124, %10
  %37 = phi i64 [ %125, %124 ], [ 0, %10 ]
  %38 = icmp slt i64 %37, %1
  br i1 %38, label %39, label %126

39:                                               ; preds = %36
  %40 = mul i64 %37, 512
  %41 = mul i64 %37, 32
  br label %42

42:                                               ; preds = %45, %39
  %43 = phi i16 [ %63, %45 ], [ 0, %39 ]
  %44 = icmp slt i16 %43, 4
  br i1 %44, label %45, label %64

45:                                               ; preds = %42
  %46 = sext i16 %43 to i64
  %47 = mul i64 %46, 128
  %48 = add i64 %40, %47
  %49 = mul i64 %48, 2
  %50 = getelementptr i8, ptr addrspace(6) %3, i64 %49
  %51 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %50, i32 0, i32 0, i32 0)
  %52 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %53 = mul i64 %46, 8
  %54 = add i64 %41, %53
  %55 = getelementptr bfloat, ptr addrspace(6) %4, i64 %54
  %56 = bitcast <128 x bfloat> %51 to <128 x i16>
  %57 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %56, <128 x i16> %19, <256 x i1> %13)
  %58 = call <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16> %57, <256 x i1> %13)
  %59 = bitcast <128 x i16> %58 to <128 x bfloat>
  %60 = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128bf16(<128 x bfloat> %59, ptr addrspace(6) %55, i32 16, <32 x i8> %52)
  %61 = extractvalue { <32 x i8>, ptr addrspace(6) } %60, 0
  %62 = extractvalue { <32 x i8>, ptr addrspace(6) } %60, 1
  call void @llvm.hivm.vstas(<32 x i8> %61, ptr addrspace(6) %62, i32 0, i32 0)
  %63 = add i16 %43, 1
  br label %42

64:                                               ; preds = %42
  call void @llvm.hivm.mem.bar.vst.vld()
  %65 = mul i64 %41, 2
  %66 = getelementptr i8, ptr addrspace(6) %4, i64 %65
  %67 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %66, i32 0, i32 14, i32 0)
  %68 = mul i64 %37, 64
  %69 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %67, <256 x i1> %13, i32 0)
  %70 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %69, float 0x3FC5555560000000, <256 x i1> %14)
  %71 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %70, float 0x3F60000000000000, <256 x i1> %14)
  %72 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %71, <256 x i1> %11, i32 0, i32 0, i32 0)
  %73 = mul i64 %68, 2
  %74 = getelementptr i8, ptr addrspace(6) %5, i64 %73
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %72, ptr addrspace(6) %74, i32 0, i32 7, i32 0, <256 x i1> %14)
  %75 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %72, <256 x i1> %13, i32 0)
  %76 = mul i64 %68, 4
  %77 = getelementptr i8, ptr addrspace(6) %6, i64 %76
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %75, ptr addrspace(6) %77, i32 0, i32 2, i32 0, <256 x i1> %16)
  call void @llvm.hivm.mem.bar.vst.vld()
  br label %78

78:                                               ; preds = %81, %64
  %79 = phi i16 [ %123, %81 ], [ 0, %64 ]
  %80 = icmp slt i16 %79, 8
  br i1 %80, label %81, label %124

81:                                               ; preds = %78
  %82 = sext i16 %79 to i64
  %83 = mul i64 %82, 64
  %84 = add i64 %40, %83
  %85 = mul i64 %82, 4
  %86 = add i64 %68, %85
  %87 = trunc i64 %86 to i32
  %88 = mul i64 %84, 2
  %89 = getelementptr i8, ptr addrspace(6) %3, i64 %88
  %90 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %89, i32 0, i32 14, i32 0)
  %91 = mul i64 %82, 32
  %92 = add i64 %40, %91
  %93 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %90, <256 x i1> %13, i32 0)
  %94 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %18, i32 %87, <256 x i1> %11)
  %95 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %6, <64 x i32> %94, <256 x i1> %11)
  %96 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %93, <64 x float> %95, <256 x i1> %11)
  %97 = bitcast <64 x float> %96 to <64 x i32>
  %98 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %96, <256 x i1> %11)
  %99 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %97, i16 28, <256 x i1> %11)
  %100 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %99, <64 x i32> %35, <256 x i1> %11)
  %101 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %98, <64 x float> %21, <256 x i1> %11)
  %102 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %22, <64 x i32> %20, <256 x i1> %101)
  %103 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %98, <64 x float> %23, <256 x i1> %11)
  %104 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %24, <64 x i32> %102, <256 x i1> %103)
  %105 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %98, <64 x float> %25, <256 x i1> %11)
  %106 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %26, <64 x i32> %104, <256 x i1> %105)
  %107 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %98, <64 x float> %27, <256 x i1> %11)
  %108 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %28, <64 x i32> %106, <256 x i1> %107)
  %109 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %98, <64 x float> %29, <256 x i1> %11)
  %110 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %30, <64 x i32> %108, <256 x i1> %109)
  %111 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %98, <64 x float> %31, <256 x i1> %11)
  %112 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %32, <64 x i32> %110, <256 x i1> %111)
  %113 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %98, <64 x float> %33, <256 x i1> %11)
  %114 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %34, <64 x i32> %112, <256 x i1> %113)
  %115 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %114, <64 x i32> %100, <256 x i1> %11)
  %116 = call { <64 x i32>, <64 x i32> } @llvm.hivm.vdintlv.v64i32(<64 x i32> %115, <64 x i32> %115)
  %117 = extractvalue { <64 x i32>, <64 x i32> } %116, 0
  %118 = extractvalue { <64 x i32>, <64 x i32> } %116, 1
  %119 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %118, i16 4, <256 x i1> %14)
  %120 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %117, <64 x i32> %119, <256 x i1> %14)
  %121 = bitcast <64 x i32> %120 to <256 x i8>
  %122 = getelementptr i8, ptr addrspace(6) %0, i64 %92
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %121, ptr addrspace(6) %122, i32 0, i32 12, i32 0, <256 x i1> %14)
  %123 = add i16 %79, 1
  br label %78

124:                                              ; preds = %78
  %125 = add i64 %37, 1
  br label %36

126:                                              ; preds = %36
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %126
  %127 = add i64 %8, 1
  br label %7, !llvm.loop !1

128:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
