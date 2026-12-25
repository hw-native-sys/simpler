; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__gate_quant_vf_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i8, ptr addrspace(6) %0, i64 8192
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 6144
  br label %4

4:                                                ; preds = %aivscope.latch, %1
  %5 = phi i64 [ %92, %aivscope.latch ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %93

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 1)
  %12 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 16, <256 x i1> %8, i32 1)
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 8, <256 x i1> %8, i32 1)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %8, i32 1)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %8, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %8, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 32, <256 x i1> %8, i32 1)
  %19 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0x3F1A36E2E0000000, <256 x i1> %8, i32 1)
  %20 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float -4.480000e+02, <256 x i1> %8, i32 1)
  %21 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 4.480000e+02, <256 x i1> %8, i32 1)
  %22 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %9, <64 x i32> %12, <256 x i1> %8)
  %23 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %9, <64 x i32> %13, <256 x i1> %8)
  %24 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %9, <64 x i32> %14, <256 x i1> %8)
  %25 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %9, <64 x i32> %15, <256 x i1> %8)
  %26 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %9, <64 x i32> %16, <256 x i1> %8)
  br label %27

27:                                               ; preds = %89, %7
  %28 = phi i16 [ %90, %89 ], [ 0, %7 ]
  %29 = icmp slt i16 %28, 16
  br i1 %29, label %30, label %91

30:                                               ; preds = %27
  %31 = sext i16 %28 to i64
  %32 = mul i64 %31, 256
  br label %33

33:                                               ; preds = %36, %30
  %34 = phi i16 [ %88, %36 ], [ 0, %30 ]
  %35 = icmp slt i16 %34, 4
  br i1 %35, label %36, label %89

36:                                               ; preds = %33
  %37 = sext i16 %34 to i64
  %38 = mul i64 %37, 64
  %39 = add i64 %32, %38
  %40 = mul i64 %39, 2
  %41 = getelementptr i8, ptr addrspace(6) %0, i64 %40
  %42 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %41, i32 0, i32 14, i32 0)
  %43 = mul i64 %37, 16
  %44 = add i64 %43, %31
  %45 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %42, <256 x i1> %10, i32 0)
  %46 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %45, <256 x i1> %8)
  %47 = bitcast <64 x float> %46 to <64 x i32>
  %48 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %47, <64 x i32> %22)
  %49 = bitcast <64 x i32> %48 to <64 x float>
  %50 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %46, <64 x float> %49, <256 x i1> %8)
  %51 = bitcast <64 x float> %50 to <64 x i32>
  %52 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %51, <64 x i32> %23)
  %53 = bitcast <64 x i32> %52 to <64 x float>
  %54 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %50, <64 x float> %53, <256 x i1> %8)
  %55 = bitcast <64 x float> %54 to <64 x i32>
  %56 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %55, <64 x i32> %24)
  %57 = bitcast <64 x i32> %56 to <64 x float>
  %58 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %54, <64 x float> %57, <256 x i1> %8)
  %59 = bitcast <64 x float> %58 to <64 x i32>
  %60 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %59, <64 x i32> %25)
  %61 = bitcast <64 x i32> %60 to <64 x float>
  %62 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %58, <64 x float> %61, <256 x i1> %8)
  %63 = bitcast <64 x float> %62 to <64 x i32>
  %64 = call <64 x i32> @llvm.hivm.vselr.v64f32(<64 x i32> %63, <64 x i32> %26)
  %65 = bitcast <64 x i32> %64 to <64 x float>
  %66 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %62, <64 x float> %65, <256 x i1> %8)
  %67 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %66, <64 x float> %19, <256 x i1> %8)
  %68 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %67, float 0x3F624924A0000000, <256 x i1> %8)
  %69 = bitcast <64 x float> %68 to <64 x i32>
  %70 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %69, i32 8388607, <256 x i1> %8)
  %71 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %70, i16 23, <256 x i1> %8)
  %72 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %71, i16 23, <256 x i1> %8)
  %73 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %71, <64 x i32> %18)
  %74 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %71, <64 x i32> %17)
  %75 = bitcast <64 x i32> %72 to <64 x float>
  %76 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %45, <64 x float> %75, <256 x i1> %8)
  %77 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %73, i16 8, <256 x i1> %8)
  %78 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %76, <64 x float> %20, <256 x i1> %8)
  %79 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %74, <64 x i32> %77, <256 x i1> %8)
  %80 = call <64 x float> @llvm.hivm.vmin.s.x.v64f32(<64 x float> %78, <64 x float> %21, <256 x i1> %8)
  %81 = bitcast <64 x i32> %79 to <128 x i16>
  %82 = call <128 x i16> @llvm.hivm.vcmax.u.x.v128i16(<128 x i16> %81, <256 x i1> %11)
  %83 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %80, <256 x i1> %8, i32 0, i32 0, i32 0)
  %84 = bitcast <256 x float8e4m3> %83 to <256 x i8>
  %85 = getelementptr i8, ptr addrspace(6) %2, i64 %39
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %84, ptr addrspace(6) %85, i32 0, i32 12, i32 0, <256 x i1> %8)
  %86 = mul i64 %44, 2
  %87 = getelementptr i8, ptr addrspace(6) %3, i64 %86
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %82, ptr addrspace(6) %87, i32 0, i32 4, i32 0, <256 x i1> undef)
  %88 = add i16 %34, 1
  br label %33

89:                                               ; preds = %33
  %90 = add i16 %28, 1
  br label %27

91:                                               ; preds = %27
  call void @llvm.hivm.mem.bar.vv.all()
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %91
  %92 = add i64 %5, 1
  br label %4, !llvm.loop !1

93:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
