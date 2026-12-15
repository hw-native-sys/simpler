; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vldsx2.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcgmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmuls.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vmul.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3>, <256 x float8e4m3>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshr.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

; Function Attrs: nounwind writeonly argmemonly
declare void @llvm.hivm.vscatter.v64u32.v300(<64 x i32>, ptr addrspace(6), <64 x i32>, <256 x i1>) #0

define void @__pypto_vf_engram_quant_0(ptr addrspace(6) %0, i64 %1, i64 %2) #1 {
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 4096
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 6144
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %140, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %141

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %12 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %13 = mul i64 %1, 16
  %14 = mul i64 %1, 128
  %15 = trunc i64 %14 to i32
  %16 = call <256 x i1> @llvm.hivm.pset.b32(i32 5)
  %17 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %18 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %10, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 3, <256 x i1> %10, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %11, i16 3, <256 x i1> %10)
  %22 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 7, <256 x i1> %10, i32 1)
  %23 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %11, i16 2, <256 x i1> %10)
  %24 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %11, i16 1, <256 x i1> %10)
  %25 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %12, i16 3, <256 x i1> %10)
  %26 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 65535, <256 x i1> %10, i32 1)
  %27 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 32, <256 x i1> %10, i32 1)
  %29 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %21, <64 x i32> %20, <256 x i1> %10)
  %30 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %23, <64 x i32> %22, <256 x i1> %10)
  %31 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %11, <64 x i32> %19, <256 x i1> %10)
  %32 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %24, <64 x i32> %19, <256 x i1> %10)
  %33 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %24, i16 3, <256 x i1> %10)
  %34 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %11, <64 x i32> %22, <256 x i1> %10)
  %35 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %29, i16 4, <256 x i1> %10)
  %36 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %33, <64 x i32> %31, <256 x i1> %10)
  %37 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %31, i16 4, <256 x i1> %10)
  %38 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %32, i16 4, <256 x i1> %10)
  %39 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %37, <64 x i32> %30, <256 x i1> %10)
  %40 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %36, i32 %15, <256 x i1> %10)
  %41 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %35, i32 8, <256 x i1> %10)
  %42 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %39, i32 8, <256 x i1> %10)
  %43 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v64i32(<64 x i32> %11, <64 x i32> %28, <256 x i1> %10)
  br label %44

44:                                               ; preds = %48, %9
  %45 = phi i64 [ %118, %48 ], [ 0, %9 ]
  %46 = phi <64 x i32> [ %117, %48 ], [ %27, %9 ]
  %47 = icmp slt i64 %45, %2
  br i1 %47, label %48, label %119

48:                                               ; preds = %44
  %49 = add i64 %13, %45
  %50 = mul i64 %49, 256
  %51 = mul i64 %50, 2
  %52 = getelementptr i8, ptr addrspace(6) %0, i64 %51
  %53 = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vldsx2.v128bf16(ptr addrspace(6) %52, i32 0, i32 12, i32 0)
  %54 = extractvalue { <128 x bfloat>, <128 x bfloat> } %53, 0
  %55 = extractvalue { <128 x bfloat>, <128 x bfloat> } %53, 1
  %56 = sdiv i64 %45, 2
  %57 = trunc i64 %56 to i32
  %58 = srem i64 %45, 2
  %59 = mul i64 %58, 16
  %60 = trunc i64 %59 to i16
  %61 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %57, <256 x i1> %10, i32 1)
  %62 = mul i64 %49, 64
  %63 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %54, <256 x i1> %17, i32 0)
  %64 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %54, <256 x i1> %17, i32 1)
  %65 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %55, <256 x i1> %17, i32 0)
  %66 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %55, <256 x i1> %17, i32 1)
  %67 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %63, <256 x i1> %10)
  %68 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %65, <256 x i1> %10)
  %69 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %64, <256 x i1> %10)
  %70 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %66, <256 x i1> %10)
  %71 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %67, <64 x float> %68, <256 x i1> %10)
  %72 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %71, <64 x float> %69, <256 x i1> %10)
  %73 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %72, <64 x float> %70, <256 x i1> %10)
  %74 = call <64 x float> @llvm.hivm.vcgmax.s.x.v64f32(<64 x float> %73, <256 x i1> %10)
  %75 = bitcast <64 x float> %74 to <64 x i32>
  %76 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %75, i16 23, <256 x i1> %16)
  %77 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %76, i32 -8, <256 x i1> %16)
  %78 = call <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32> %77, i32 0, <256 x i1> %16)
  %79 = call <64 x i32> @llvm.hivm.vmuls.s.x.v64i32(<64 x i32> %78, i32 -1, <256 x i1> %16)
  %80 = call <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32> %78, i32 1, <256 x i1> %16)
  %81 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %78, <64 x i32> %25)
  %82 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %79, i32 254, <256 x i1> %16)
  %83 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %81, <64 x i32> %41)
  %84 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %81, <64 x i32> %35)
  %85 = call <64 x i32> @llvm.hivm.vmul.s.x.v64i32(<64 x i32> %82, <64 x i32> %80, <256 x i1> %16)
  %86 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %83, i16 8, <256 x i1> %10)
  %87 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %85, i16 23, <256 x i1> %16)
  %88 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %84, <64 x i32> %86, <256 x i1> %10)
  %89 = bitcast <64 x i32> %87 to <64 x float>
  %90 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %87, <64 x i32> %25)
  %91 = bitcast <64 x i32> %90 to <64 x float>
  %92 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %88, i16 %60, <256 x i1> %10)
  %93 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %63, <64 x float> %91, <256 x i1> %10)
  %94 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %91, <256 x i1> %10)
  %95 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %64, <64 x float> %91, <256 x i1> %10)
  %96 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %66, <64 x float> %91, <256 x i1> %10)
  %97 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %93, float -4.480000e+02, <256 x i1> %10)
  %98 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %94, float -4.480000e+02, <256 x i1> %10)
  %99 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %95, float -4.480000e+02, <256 x i1> %10)
  %100 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %96, float -4.480000e+02, <256 x i1> %10)
  %101 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %97, float 4.480000e+02, <256 x i1> %10)
  %102 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %98, float 4.480000e+02, <256 x i1> %10)
  %103 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %99, float 4.480000e+02, <256 x i1> %10)
  %104 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %100, float 4.480000e+02, <256 x i1> %10)
  %105 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %101, <256 x i1> %10, i32 0, i32 0, i32 0)
  %106 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %102, <256 x i1> %10, i32 0, i32 0, i32 1)
  %107 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %103, <256 x i1> %10, i32 0, i32 0, i32 2)
  %108 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %104, <256 x i1> %10, i32 0, i32 0, i32 3)
  %109 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %105, <256 x float8e4m3> %106, <256 x i1> %18)
  %110 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %109, <256 x float8e4m3> %107, <256 x i1> %18)
  %111 = call <256 x float8e4m3> @llvm.hivm.vor.x.v256fp8e4m3(<256 x float8e4m3> %110, <256 x float8e4m3> %108, <256 x i1> %18)
  %112 = bitcast <256 x float8e4m3> %111 to <64 x i32>
  %113 = mul i64 %62, 4
  %114 = getelementptr i8, ptr addrspace(6) %4, i64 %113
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %112, ptr addrspace(6) %114, i32 0, i32 2, i32 0, <256 x i1> %10)
  %115 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %34, <64 x i32> %61, <256 x i1> %10)
  %116 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %92, <64 x i32> %27, <256 x i1> %115)
  %117 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %46, <64 x i32> %116, <256 x i1> %10)
  %118 = add i64 %45, 1
  br label %44

119:                                              ; preds = %44
  %120 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %46, <64 x i32> %42)
  %121 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %46, <64 x i32> %39)
  %122 = call <64 x i32> @llvm.hivm.vshr.u.x.v64i32(<64 x i32> %120, <64 x i32> %38, <256 x i1> %10)
  %123 = call <64 x i32> @llvm.hivm.vshr.u.x.v64i32(<64 x i32> %121, <64 x i32> %38, <256 x i1> %10)
  %124 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %122, <64 x i32> %26, <256 x i1> %10)
  %125 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %123, <64 x i32> %26, <256 x i1> %10)
  %126 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %124, i16 16, <256 x i1> %10)
  %127 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %125, <64 x i32> %126, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vst.vst()
  %128 = sub i64 16, %2
  call void @llvm.hivm.vscatter.v64u32.v300(<64 x i32> %127, ptr addrspace(6) %5, <64 x i32> %40, <256 x i1> %43)
  br label %129

129:                                              ; preds = %132, %119
  %130 = phi i64 [ %138, %132 ], [ 0, %119 ]
  %131 = icmp slt i64 %130, %128
  br i1 %131, label %132, label %139

132:                                              ; preds = %129
  %133 = add i64 %2, %130
  %134 = add i64 %13, %133
  %135 = mul i64 %134, 64
  %136 = mul i64 %135, 4
  %137 = getelementptr i8, ptr addrspace(6) %4, i64 %136
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %27, ptr addrspace(6) %137, i32 0, i32 2, i32 0, <256 x i1> %10)
  %138 = add i64 %130, 1
  br label %129

139:                                              ; preds = %129
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %139
  %140 = add i64 %7, 1
  br label %6, !llvm.loop !1

141:                                              ; preds = %6
  ret void
}

attributes #0 = { nounwind writeonly argmemonly }
attributes #1 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
