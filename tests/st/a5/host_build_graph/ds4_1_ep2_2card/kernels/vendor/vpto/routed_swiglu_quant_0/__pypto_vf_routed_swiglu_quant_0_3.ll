; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vneg.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmins.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

define void @__pypto_vf_routed_swiglu_quant_0_3(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 25496
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 65104
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 83536
  %6 = getelementptr i8, ptr addrspace(6) %0, i64 28224
  %7 = getelementptr i32, ptr addrspace(6) %0, i64 16272
  br label %8

8:                                                ; preds = %aivscope.latch, %2
  %9 = phi i64 [ %112, %aivscope.latch ], [ 0, %2 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %113

11:                                               ; preds = %8
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %13 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %15 = call <256 x i1> @llvm.hivm.pset.b32(i32 2)
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 63, <256 x i1> %12, i32 1)
  %18 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %13, i32 32, <256 x i1> %12)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 254, <256 x i1> %12, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %18, <64 x i32> %17, <256 x i1> %12)
  %21 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %14, <256 x i1> %12)
  br label %22

22:                                               ; preds = %79, %11
  %23 = phi i64 [ %80, %79 ], [ 0, %11 ]
  %24 = icmp slt i64 %23, %1
  br i1 %24, label %25, label %81

25:                                               ; preds = %22
  %26 = trunc i64 %23 to i32
  %27 = mul i64 %23, 2304
  %28 = mul i64 %23, 36
  %29 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %26, <256 x i1> %12, i32 1)
  %30 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %3, <64 x i32> %29, <256 x i1> %12)
  br label %31

31:                                               ; preds = %34, %25
  %32 = phi i16 [ %78, %34 ], [ 0, %25 ]
  %33 = icmp slt i16 %32, 36
  br i1 %33, label %34, label %79

34:                                               ; preds = %31
  %35 = sext i16 %32 to i64
  %36 = mul i64 %35, 64
  %37 = add i64 %27, %36
  %38 = mul i64 %37, 2
  %39 = getelementptr i8, ptr addrspace(6) %4, i64 %38
  %40 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %39, i32 0, i32 14, i32 0)
  %41 = mul i64 %37, 2
  %42 = getelementptr i8, ptr addrspace(6) %5, i64 %41
  %43 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %42, i32 0, i32 14, i32 0)
  %44 = add i64 %28, %35
  %45 = mul i64 %44, 8
  %46 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %40, <256 x i1> %16, i32 0)
  %47 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %43, <256 x i1> %16, i32 0)
  %48 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %46, float 1.000000e+01, <256 x i1> %12)
  %49 = call <64 x float> @llvm.hivm.vmins.s.x.v64f32(<64 x float> %47, float 1.000000e+01, <256 x i1> %12)
  %50 = call <64 x float> @llvm.hivm.vneg.x.v64f32(<64 x float> %48, <256 x i1> %12)
  %51 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %49, float -1.000000e+01, <256 x i1> %12)
  %52 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %50, <256 x i1> %12)
  %53 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %52, float 1.000000e+00, <256 x i1> %12)
  %54 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %48, <64 x float> %53, <256 x i1> %12)
  %55 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %51, <256 x i1> %12)
  %56 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %55, <64 x float> %30, <256 x i1> %12)
  %57 = call <64 x float> @llvm.hivm.vabs.x.v64f32(<64 x float> %56, <256 x i1> %12)
  %58 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %57, <256 x i1> %14)
  %59 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %57, <256 x i1> %21)
  %60 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %58, <256 x i1> %12, i32 1)
  %61 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %59, <256 x i1> %12, i32 1)
  %62 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %61, <64 x float> %60, <256 x i1> %21)
  %63 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %62, float 0x3F1A36E2E0000000, <256 x i1> %12)
  %64 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %63, float 0x3F624924A0000000, <256 x i1> %12)
  %65 = bitcast <64 x float> %64 to <64 x i32>
  %66 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %65, i32 8388607, <256 x i1> %12)
  %67 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %66, i16 23, <256 x i1> %12)
  %68 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %19, <64 x i32> %67, <256 x i1> %12)
  %69 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %67, <64 x i32> %20)
  %70 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %68, i16 23, <256 x i1> %12)
  %71 = bitcast <64 x i32> %70 to <64 x float>
  %72 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %56, <64 x float> %71, <256 x i1> %12)
  %73 = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %72, <256 x i1> %12, i32 0, i32 1, i32 0)
  %74 = bitcast <256 x float8e4m3> %73 to <256 x i8>
  %75 = getelementptr i8, ptr addrspace(6) %6, i64 %37
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %74, ptr addrspace(6) %75, i32 0, i32 12, i32 0, <256 x i1> %12)
  %76 = mul i64 %45, 4
  %77 = getelementptr i8, ptr addrspace(6) %7, i64 %76
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %69, ptr addrspace(6) %77, i32 0, i32 2, i32 0, <256 x i1> %15)
  %78 = add i16 %32, 1
  br label %31

79:                                               ; preds = %31
  %80 = add i64 %23, 1
  br label %22

81:                                               ; preds = %22
  call void @llvm.hivm.mem.bar.vst.vld()
  %82 = mul i64 %1, 72
  %83 = add i64 %82, 63
  %84 = sdiv i64 %83, 64
  %85 = mul i64 %84, 64
  %86 = icmp ne i64 %83, %85
  %87 = icmp slt i64 %83, 0
  %88 = icmp ne i1 %87, false
  %89 = and i1 %86, %88
  %90 = add i64 %84, -1
  %91 = select i1 %89, i64 %90, i64 %84
  %92 = sub i64 %82, 1
  %93 = trunc i64 %92 to i32
  %94 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %12, i32 1)
  br label %95

95:                                               ; preds = %98, %81
  %96 = phi i64 [ %110, %98 ], [ 0, %81 ]
  %97 = icmp slt i64 %96, %91
  br i1 %97, label %98, label %111

98:                                               ; preds = %95
  %99 = mul i64 %96, 64
  %100 = trunc i64 %99 to i32
  %101 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %13, i32 %100, <256 x i1> %12)
  %102 = call <64 x i32> @llvm.hivm.vmins.u.x.v64i32(<64 x i32> %101, i32 %93, <256 x i1> %12)
  %103 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %102, i16 1, <256 x i1> %12)
  %104 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %102, <64 x i32> %94, <256 x i1> %12)
  %105 = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %103, i16 3, <256 x i1> %12)
  %106 = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %105, <64 x i32> %104, <256 x i1> %12)
  %107 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %7, <64 x i32> %106, <256 x i1> %12)
  %108 = bitcast <64 x i32> %107 to <256 x i8>
  %109 = getelementptr i8, ptr addrspace(6) %0, i64 %99
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %108, ptr addrspace(6) %109, i32 0, i32 12, i32 0, <256 x i1> %12)
  %110 = add i64 %96, 1
  br label %95

111:                                              ; preds = %95
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %111
  %112 = add i64 %9, 1
  br label %8, !llvm.loop !1

113:                                              ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
