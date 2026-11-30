; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vldsx2.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmax.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmaxs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmins.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3>, <256 x float8e4m3>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare void @llvm.hivm.mem.bar.vst.vst()

declare { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128i16(<128 x i16>, ptr addrspace(6), i32, <32 x i8>)

declare void @llvm.hivm.vstas(<32 x i8>, ptr addrspace(6), i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare <256 x i8> @llvm.hivm.vdups.z.v256i8(i8, <256 x i1>, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b8.v300(i32)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6), i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_proj_o_a_quant_2_aiv_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 5120
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 15520
  %5 = getelementptr i8, ptr addrspace(6) %0, i64 20480
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 15360
  br label %7

7:                                                ; preds = %aivscope.latch, %2
  %8 = phi i64 [ %142, %aivscope.latch ], [ 0, %2 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %143

10:                                               ; preds = %7
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %12 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %13 = add i64 %1, 1
  %14 = sdiv i64 %13, 2
  %15 = mul i64 %14, 2
  %16 = icmp ne i64 %13, %15
  %17 = icmp slt i64 %13, 0
  %18 = icmp ne i1 %17, false
  %19 = and i1 %16, %18
  %20 = add i64 %14, -1
  %21 = select i1 %19, i64 %20, i64 %14
  %22 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %23 = call <256 x i1> @llvm.hivm.pset.b16(i32 5)
  %24 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %25 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %12, i16 4, <256 x i1> %11)
  %26 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %11, i32 1)
  %27 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32640, <256 x i1> %11, i32 1)
  %28 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 1024, <256 x i1> %11, i32 1)
  %29 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32512, <256 x i1> %11, i32 1)
  br label %30

30:                                               ; preds = %33, %10
  %31 = phi i64 [ %87, %33 ], [ 0, %10 ]
  %32 = icmp slt i64 %31, %21
  br i1 %32, label %33, label %88

33:                                               ; preds = %30
  %34 = mul i64 %31, 256
  %35 = mul i64 %34, 2
  %36 = getelementptr i8, ptr addrspace(6) %0, i64 %35
  %37 = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vldsx2.v128bf16(ptr addrspace(6) %36, i32 0, i32 12, i32 0)
  %38 = extractvalue { <128 x bfloat>, <128 x bfloat> } %37, 0
  %39 = extractvalue { <128 x bfloat>, <128 x bfloat> } %37, 1
  %40 = mul i64 %31, 64
  %41 = mul i64 %31, 8
  %42 = getelementptr i16, ptr addrspace(6) %4, i64 %41
  %43 = bitcast <128 x bfloat> %38 to <128 x i16>
  %44 = bitcast <128 x bfloat> %39 to <128 x i16>
  %45 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %43, <128 x i16> %27, <256 x i1> %11)
  %46 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %44, <128 x i16> %27, <256 x i1> %11)
  %47 = call <128 x i16> @llvm.hivm.vmax.u.x.v128i16(<128 x i16> %45, <128 x i16> %46, <256 x i1> %11)
  %48 = call <128 x i16> @llvm.hivm.vcgmax.u.x.v128i16(<128 x i16> %47, <256 x i1> %11)
  %49 = call <128 x i16> @llvm.hivm.vmaxs.u.x.v128i16(<128 x i16> %48, i16 1024, <256 x i1> %23)
  %50 = call <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16> %49, <128 x i16> %28, <256 x i1> %23)
  %51 = call <128 x i16> @llvm.hivm.vmins.u.x.v128i16(<128 x i16> %50, i16 128, <256 x i1> %23)
  %52 = call <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16> %29, <128 x i16> %50, <256 x i1> %23)
  %53 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %50, i16 7, <256 x i1> %23)
  %54 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %51, i16 7, <256 x i1> %23)
  %55 = call <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16> %26, <128 x i16> %54, <256 x i1> %23)
  %56 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %52, <128 x i16> %55, <256 x i1> %23)
  %57 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %56, <128 x i16> %25)
  %58 = bitcast <128 x i16> %57 to <128 x bfloat>
  %59 = call <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat> %38, <128 x bfloat> %58, <256 x i1> %11)
  %60 = call <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat> %39, <128 x bfloat> %58, <256 x i1> %11)
  %61 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %59, <256 x i1> %11, i32 0)
  %62 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %59, <256 x i1> %11, i32 1)
  %63 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %60, <256 x i1> %11, i32 0)
  %64 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %60, <256 x i1> %11, i32 1)
  %65 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %61, float -4.480000e+02, <256 x i1> %22)
  %66 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %63, float -4.480000e+02, <256 x i1> %22)
  %67 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %62, float -4.480000e+02, <256 x i1> %22)
  %68 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %64, float -4.480000e+02, <256 x i1> %22)
  %69 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %65, float 4.480000e+02, <256 x i1> %22)
  %70 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %66, float 4.480000e+02, <256 x i1> %22)
  %71 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %67, float 4.480000e+02, <256 x i1> %22)
  %72 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %68, float 4.480000e+02, <256 x i1> %22)
  %73 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %69, <256 x i1> %22, i32 0, i32 0, i32 0)
  %74 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %70, <256 x i1> %22, i32 0, i32 0, i32 1)
  %75 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %71, <256 x i1> %22, i32 0, i32 0, i32 2)
  %76 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %72, <256 x i1> %22, i32 0, i32 0, i32 3)
  %77 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %73, <256 x float8e4m3> %74, <256 x i1> %24)
  %78 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %77, <256 x float8e4m3> %75, <256 x i1> %24)
  %79 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %78, <256 x float8e4m3> %76, <256 x i1> %24)
  %80 = bitcast <256 x float8e4m3> %79 to <64 x i32>
  %81 = mul i64 %40, 4
  %82 = getelementptr i8, ptr addrspace(6) %3, i64 %81
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %80, ptr addrspace(6) %82, i32 0, i32 2, i32 0, <256 x i1> %22)
  %83 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  call void @llvm.hivm.mem.bar.vst.vst()
  %84 = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128i16(<128 x i16> %53, ptr addrspace(6) %42, i32 16, <32 x i8> %83)
  %85 = extractvalue { <32 x i8>, ptr addrspace(6) } %84, 0
  %86 = extractvalue { <32 x i8>, ptr addrspace(6) } %84, 1
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vstas(<32 x i8> %85, ptr addrspace(6) %86, i32 0, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %87 = add i64 %31, 1
  br label %30

88:                                               ; preds = %30
  %89 = sub i64 80, %1
  %90 = call <256 x i8> @llvm.hivm.vdups.z.v256i8(i8 0, <256 x i1> %24, i32 1)
  call void @llvm.hivm.mem.bar.vst.vst()
  %91 = call { <256 x i1>, i32 } @llvm.hivm.plt.b8.v300(i32 128)
  %92 = extractvalue { <256 x i1>, i32 } %91, 0
  %93 = extractvalue { <256 x i1>, i32 } %91, 1
  br label %94

94:                                               ; preds = %97, %88
  %95 = phi i64 [ %107, %97 ], [ 0, %88 ]
  %96 = icmp slt i64 %95, %89
  br i1 %96, label %97, label %108

97:                                               ; preds = %94
  %98 = add i64 %1, %95
  %99 = mul i64 %98, 128
  %100 = getelementptr i8, ptr addrspace(6) %5, i64 %99
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %90, ptr addrspace(6) %100, i32 0, i32 0, i32 0, <256 x i1> %92)
  %101 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %102 = mul i64 %98, 4
  %103 = getelementptr i16, ptr addrspace(6) %4, i64 %102
  call void @llvm.hivm.mem.bar.vst.vst()
  %104 = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128i16(<128 x i16> %26, ptr addrspace(6) %103, i32 8, <32 x i8> %101)
  %105 = extractvalue { <32 x i8>, ptr addrspace(6) } %104, 0
  %106 = extractvalue { <32 x i8>, ptr addrspace(6) } %104, 1
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vstas(<32 x i8> %105, ptr addrspace(6) %106, i32 0, i32 0)
  call void @llvm.hivm.mem.bar.vst.vst()
  %107 = add i64 %95, 1
  br label %94

108:                                              ; preds = %94
  %109 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %110 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 15, <256 x i1> %11, i32 1)
  %111 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %112 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 16, <256 x i1> %11, i32 1)
  %113 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %109, <128 x i16> %110, <256 x i1> %111)
  %114 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %109, <128 x i16> %112, <256 x i1> %111)
  %115 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %113, i16 2, <256 x i1> %111)
  %116 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %114, i16 3, <256 x i1> %111)
  %117 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %115, <128 x i16> %116, <256 x i1> %111)
  %118 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %117, i16 1, <256 x i1> %111)
  call void @llvm.hivm.mem.bar.vst.vld()
  %119 = call <256 x i1> @llvm.hivm.pset.b16(i32 7)
  %120 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 64)
  %121 = extractvalue { <256 x i1>, i32 } %120, 0
  %122 = extractvalue { <256 x i1>, i32 } %120, 1
  %123 = getelementptr i16, ptr addrspace(6) %4, i64 0
  %124 = getelementptr i16, ptr addrspace(6) %6, i64 0
  %125 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %119, <256 x i1> %121, <256 x i1> %11)
  br label %126

126:                                              ; preds = %131, %108
  %127 = phi i16 [ %140, %131 ], [ 0, %108 ]
  %128 = phi ptr addrspace(6) [ %134, %131 ], [ %123, %108 ]
  %129 = phi ptr addrspace(6) [ %139, %131 ], [ %124, %108 ]
  %130 = icmp slt i16 %127, 5
  br i1 %130, label %131, label %141

131:                                              ; preds = %126
  %132 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %128, i32 128, i32 0, i32 1)
  %133 = extractvalue { <128 x i16>, ptr addrspace(6) } %132, 0
  %134 = extractvalue { <128 x i16>, ptr addrspace(6) } %132, 1
  %135 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %133, <128 x i16> %118)
  %136 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %133, <128 x i16> %117)
  %137 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %135, i16 8, <256 x i1> %111)
  %138 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %136, <128 x i16> %137, <256 x i1> %111)
  %139 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128i16(<128 x i16> %138, ptr addrspace(6) %129, i32 64, i32 1, i32 1, <256 x i1> %125)
  call void @llvm.hivm.mem.bar.vv.all()
  %140 = add i16 %127, 1
  br label %126

141:                                              ; preds = %126
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %141
  %142 = add i64 %8, 1
  br label %7, !llvm.loop !1

143:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
