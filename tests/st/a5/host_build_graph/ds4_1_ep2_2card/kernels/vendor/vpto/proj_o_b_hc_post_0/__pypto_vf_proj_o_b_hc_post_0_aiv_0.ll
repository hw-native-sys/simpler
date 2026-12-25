; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_proj_o_b_hc_post_0_aiv_0(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3) #0 {
  %5 = getelementptr float, ptr addrspace(6) %1, i64 448
  %6 = getelementptr float, ptr addrspace(6) %1, i64 18368
  br label %7

7:                                                ; preds = %aivscope.latch, %4
  %8 = phi i64 [ %140, %aivscope.latch ], [ 0, %4 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %141

10:                                               ; preds = %7
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %13

13:                                               ; preds = %137, %10
  %14 = phi i64 [ %138, %137 ], [ 0, %10 ]
  %15 = icmp slt i64 %14, %2
  br i1 %15, label %16, label %139

16:                                               ; preds = %13
  %17 = add i64 %3, %14
  %18 = mul i64 %17, 160
  %19 = add i64 %18, 64
  %20 = add i64 %18, 96
  %21 = mul i64 %18, 4
  %22 = getelementptr i8, ptr addrspace(6) %0, i64 %21
  %23 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %22, i32 0, i32 0, i32 0)
  %24 = mul i64 %19, 4
  %25 = getelementptr i8, ptr addrspace(6) %0, i64 %24
  %26 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %25, i32 0, i32 0, i32 0)
  %27 = mul i64 %20, 4
  %28 = getelementptr i8, ptr addrspace(6) %0, i64 %27
  %29 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %28, i32 0, i32 0, i32 0)
  %30 = mul i64 %14, 640
  %31 = add i64 %30, 160
  %32 = add i64 %30, 320
  %33 = add i64 %30, 480
  %34 = add i64 %30, 64
  %35 = add i64 %30, 224
  %36 = add i64 %30, 384
  %37 = add i64 %30, 544
  %38 = add i64 %30, 96
  %39 = add i64 %30, 256
  %40 = add i64 %30, 416
  %41 = add i64 %30, 576
  %42 = mul i64 %30, 4
  %43 = getelementptr i8, ptr addrspace(6) %5, i64 %42
  %44 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %43, i32 0, i32 0, i32 0)
  %45 = mul i64 %31, 4
  %46 = getelementptr i8, ptr addrspace(6) %5, i64 %45
  %47 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %46, i32 0, i32 0, i32 0)
  %48 = mul i64 %32, 4
  %49 = getelementptr i8, ptr addrspace(6) %5, i64 %48
  %50 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %49, i32 0, i32 0, i32 0)
  %51 = mul i64 %33, 4
  %52 = getelementptr i8, ptr addrspace(6) %5, i64 %51
  %53 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %52, i32 0, i32 0, i32 0)
  %54 = mul i64 %34, 4
  %55 = getelementptr i8, ptr addrspace(6) %5, i64 %54
  %56 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %55, i32 0, i32 0, i32 0)
  %57 = mul i64 %35, 4
  %58 = getelementptr i8, ptr addrspace(6) %5, i64 %57
  %59 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %58, i32 0, i32 0, i32 0)
  %60 = mul i64 %36, 4
  %61 = getelementptr i8, ptr addrspace(6) %5, i64 %60
  %62 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %61, i32 0, i32 0, i32 0)
  %63 = mul i64 %37, 4
  %64 = getelementptr i8, ptr addrspace(6) %5, i64 %63
  %65 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %64, i32 0, i32 0, i32 0)
  %66 = mul i64 %38, 4
  %67 = getelementptr i8, ptr addrspace(6) %5, i64 %66
  %68 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %67, i32 0, i32 0, i32 0)
  %69 = mul i64 %39, 4
  %70 = getelementptr i8, ptr addrspace(6) %5, i64 %69
  %71 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %70, i32 0, i32 0, i32 0)
  %72 = mul i64 %40, 4
  %73 = getelementptr i8, ptr addrspace(6) %5, i64 %72
  %74 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %73, i32 0, i32 0, i32 0)
  %75 = mul i64 %41, 4
  %76 = getelementptr i8, ptr addrspace(6) %5, i64 %75
  %77 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %76, i32 0, i32 0, i32 0)
  %78 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %23, <256 x i1> %11, i32 0, i32 0, i32 0)
  %79 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %26, <256 x i1> %11, i32 0, i32 0, i32 0)
  %80 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %29, <256 x i1> %11, i32 0, i32 0, i32 0)
  %81 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %78, <256 x i1> %12, i32 0)
  %82 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %79, <256 x i1> %12, i32 0)
  %83 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %80, <256 x i1> %12, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  %84 = mul i64 %14, 8
  %85 = mul i64 %14, 16
  br label %86

86:                                               ; preds = %89, %16
  %87 = phi i16 [ %136, %89 ], [ 0, %16 ]
  %88 = icmp slt i16 %87, 4
  br i1 %88, label %89, label %137

89:                                               ; preds = %86
  %90 = sext i16 %87 to i64
  %91 = add i64 %84, %90
  %92 = mul i64 %91, 4
  %93 = getelementptr i8, ptr addrspace(6) %6, i64 %92
  %94 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %93, i32 0, i32 3, i32 0)
  %95 = add i64 %85, %90
  %96 = add i64 %95, 4
  %97 = mul i64 %95, 4
  %98 = getelementptr i8, ptr addrspace(6) %1, i64 %97
  %99 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %98, i32 0, i32 3, i32 0)
  %100 = add i64 %95, 8
  %101 = mul i64 %96, 4
  %102 = getelementptr i8, ptr addrspace(6) %1, i64 %101
  %103 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %102, i32 0, i32 3, i32 0)
  %104 = add i64 %95, 12
  %105 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %81, <64 x float> %94, <256 x i1> %11)
  %106 = mul i64 %90, 160
  %107 = add i64 %30, %106
  %108 = add i64 %107, 64
  %109 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %82, <64 x float> %94, <256 x i1> %11)
  %110 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %83, <64 x float> %94, <256 x i1> %11)
  %111 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %105, <64 x float> %44, <64 x float> %99, <256 x i1> %11)
  %112 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %109, <64 x float> %56, <64 x float> %99, <256 x i1> %11)
  %113 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %110, <64 x float> %68, <64 x float> %99, <256 x i1> %11)
  %114 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %111, <64 x float> %47, <64 x float> %103, <256 x i1> %11)
  %115 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %112, <64 x float> %59, <64 x float> %103, <256 x i1> %11)
  %116 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %113, <64 x float> %71, <64 x float> %103, <256 x i1> %11)
  %117 = mul i64 %100, 4
  %118 = getelementptr i8, ptr addrspace(6) %1, i64 %117
  %119 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %118, i32 0, i32 3, i32 0)
  %120 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %114, <64 x float> %50, <64 x float> %119, <256 x i1> %11)
  %121 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %115, <64 x float> %62, <64 x float> %119, <256 x i1> %11)
  %122 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %116, <64 x float> %74, <64 x float> %119, <256 x i1> %11)
  %123 = mul i64 %104, 4
  %124 = getelementptr i8, ptr addrspace(6) %1, i64 %123
  %125 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %124, i32 0, i32 3, i32 0)
  %126 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %120, <64 x float> %53, <64 x float> %125, <256 x i1> %11)
  %127 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %121, <64 x float> %65, <64 x float> %125, <256 x i1> %11)
  %128 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %122, <64 x float> %77, <64 x float> %125, <256 x i1> %11)
  %129 = mul i64 %107, 4
  %130 = getelementptr i8, ptr addrspace(6) %5, i64 %129
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %126, ptr addrspace(6) %130, i32 0, i32 2, i32 0, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vst.vst()
  %131 = mul i64 %108, 4
  %132 = getelementptr i8, ptr addrspace(6) %5, i64 %131
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %127, ptr addrspace(6) %132, i32 0, i32 2, i32 0, <256 x i1> %11)
  %133 = add i64 %107, 96
  call void @llvm.hivm.mem.bar.vst.vst()
  %134 = mul i64 %133, 4
  %135 = getelementptr i8, ptr addrspace(6) %5, i64 %134
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %128, ptr addrspace(6) %135, i32 0, i32 2, i32 0, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vv.all()
  %136 = add i16 %87, 1
  br label %86

137:                                              ; preds = %86
  call void @llvm.hivm.mem.bar.vv.all()
  %138 = add i64 %14, 1
  br label %13

139:                                              ; preds = %13
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %139
  %140 = add i64 %8, 1
  br label %7, !llvm.loop !1

141:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
