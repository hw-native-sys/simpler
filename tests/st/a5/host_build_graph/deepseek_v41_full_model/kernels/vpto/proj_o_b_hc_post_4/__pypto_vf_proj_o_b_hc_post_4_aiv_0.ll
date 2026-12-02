; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

define void @__pypto_vf_proj_o_b_hc_post_4_aiv_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 1280
  %3 = getelementptr float, ptr addrspace(6) %0, i64 3840
  %4 = getelementptr float, ptr addrspace(6) %0, i64 29440
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %151, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %152

8:                                                ; preds = %5
  %9 = getelementptr bfloat, ptr addrspace(6) %2, i64 0
  %10 = getelementptr float, ptr addrspace(6) %3, i64 0
  %11 = getelementptr float, ptr addrspace(6) %3, i64 160
  %12 = getelementptr float, ptr addrspace(6) %3, i64 320
  %13 = getelementptr float, ptr addrspace(6) %3, i64 480
  %14 = getelementptr bfloat, ptr addrspace(6) %2, i64 64
  %15 = getelementptr float, ptr addrspace(6) %3, i64 64
  %16 = getelementptr float, ptr addrspace(6) %3, i64 224
  %17 = getelementptr float, ptr addrspace(6) %3, i64 384
  %18 = getelementptr float, ptr addrspace(6) %3, i64 544
  %19 = getelementptr bfloat, ptr addrspace(6) %2, i64 96
  %20 = getelementptr float, ptr addrspace(6) %3, i64 96
  %21 = getelementptr float, ptr addrspace(6) %3, i64 256
  %22 = getelementptr float, ptr addrspace(6) %3, i64 416
  %23 = getelementptr float, ptr addrspace(6) %3, i64 576
  %24 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %25 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %26

26:                                               ; preds = %148, %8
  %27 = phi i16 [ %149, %148 ], [ 0, %8 ]
  %28 = phi ptr addrspace(6) [ %47, %148 ], [ %9, %8 ]
  %29 = phi ptr addrspace(6) [ %58, %148 ], [ %10, %8 ]
  %30 = phi ptr addrspace(6) [ %61, %148 ], [ %11, %8 ]
  %31 = phi ptr addrspace(6) [ %64, %148 ], [ %12, %8 ]
  %32 = phi ptr addrspace(6) [ %67, %148 ], [ %13, %8 ]
  %33 = phi ptr addrspace(6) [ %50, %148 ], [ %14, %8 ]
  %34 = phi ptr addrspace(6) [ %70, %148 ], [ %15, %8 ]
  %35 = phi ptr addrspace(6) [ %73, %148 ], [ %16, %8 ]
  %36 = phi ptr addrspace(6) [ %76, %148 ], [ %17, %8 ]
  %37 = phi ptr addrspace(6) [ %79, %148 ], [ %18, %8 ]
  %38 = phi ptr addrspace(6) [ %53, %148 ], [ %19, %8 ]
  %39 = phi ptr addrspace(6) [ %82, %148 ], [ %20, %8 ]
  %40 = phi ptr addrspace(6) [ %85, %148 ], [ %21, %8 ]
  %41 = phi ptr addrspace(6) [ %88, %148 ], [ %22, %8 ]
  %42 = phi ptr addrspace(6) [ %91, %148 ], [ %23, %8 ]
  %43 = icmp slt i16 %27, 8
  br i1 %43, label %44, label %150

44:                                               ; preds = %26
  %45 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %28, i32 320, i32 14, i32 1)
  %46 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %45, 0
  %47 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %45, 1
  %48 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %33, i32 320, i32 14, i32 1)
  %49 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %48, 0
  %50 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %48, 1
  %51 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %38, i32 320, i32 14, i32 1)
  %52 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %51, 0
  %53 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %51, 1
  %54 = sext i16 %27 to i64
  %55 = mul i64 %54, 640
  %56 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %29, i32 2560, i32 0, i32 1)
  %57 = extractvalue { <64 x float>, ptr addrspace(6) } %56, 0
  %58 = extractvalue { <64 x float>, ptr addrspace(6) } %56, 1
  %59 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %30, i32 2560, i32 0, i32 1)
  %60 = extractvalue { <64 x float>, ptr addrspace(6) } %59, 0
  %61 = extractvalue { <64 x float>, ptr addrspace(6) } %59, 1
  %62 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %31, i32 2560, i32 0, i32 1)
  %63 = extractvalue { <64 x float>, ptr addrspace(6) } %62, 0
  %64 = extractvalue { <64 x float>, ptr addrspace(6) } %62, 1
  %65 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %32, i32 2560, i32 0, i32 1)
  %66 = extractvalue { <64 x float>, ptr addrspace(6) } %65, 0
  %67 = extractvalue { <64 x float>, ptr addrspace(6) } %65, 1
  %68 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %34, i32 2560, i32 0, i32 1)
  %69 = extractvalue { <64 x float>, ptr addrspace(6) } %68, 0
  %70 = extractvalue { <64 x float>, ptr addrspace(6) } %68, 1
  %71 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %35, i32 2560, i32 0, i32 1)
  %72 = extractvalue { <64 x float>, ptr addrspace(6) } %71, 0
  %73 = extractvalue { <64 x float>, ptr addrspace(6) } %71, 1
  %74 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %36, i32 2560, i32 0, i32 1)
  %75 = extractvalue { <64 x float>, ptr addrspace(6) } %74, 0
  %76 = extractvalue { <64 x float>, ptr addrspace(6) } %74, 1
  %77 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %37, i32 2560, i32 0, i32 1)
  %78 = extractvalue { <64 x float>, ptr addrspace(6) } %77, 0
  %79 = extractvalue { <64 x float>, ptr addrspace(6) } %77, 1
  %80 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %39, i32 2560, i32 0, i32 1)
  %81 = extractvalue { <64 x float>, ptr addrspace(6) } %80, 0
  %82 = extractvalue { <64 x float>, ptr addrspace(6) } %80, 1
  %83 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %40, i32 2560, i32 0, i32 1)
  %84 = extractvalue { <64 x float>, ptr addrspace(6) } %83, 0
  %85 = extractvalue { <64 x float>, ptr addrspace(6) } %83, 1
  %86 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %41, i32 2560, i32 0, i32 1)
  %87 = extractvalue { <64 x float>, ptr addrspace(6) } %86, 0
  %88 = extractvalue { <64 x float>, ptr addrspace(6) } %86, 1
  %89 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %42, i32 2560, i32 0, i32 1)
  %90 = extractvalue { <64 x float>, ptr addrspace(6) } %89, 0
  %91 = extractvalue { <64 x float>, ptr addrspace(6) } %89, 1
  %92 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %46, <256 x i1> %25, i32 0)
  %93 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %49, <256 x i1> %25, i32 0)
  %94 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %52, <256 x i1> %25, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  %95 = mul i64 %54, 8
  %96 = mul i64 %54, 16
  br label %97

97:                                               ; preds = %100, %44
  %98 = phi i16 [ %147, %100 ], [ 0, %44 ]
  %99 = icmp slt i16 %98, 4
  br i1 %99, label %100, label %148

100:                                              ; preds = %97
  %101 = sext i16 %98 to i64
  %102 = add i64 %95, %101
  %103 = mul i64 %102, 4
  %104 = getelementptr i8, ptr addrspace(6) %4, i64 %103
  %105 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %104, i32 0, i32 3, i32 0)
  %106 = add i64 %96, %101
  %107 = add i64 %106, 4
  %108 = mul i64 %106, 4
  %109 = getelementptr i8, ptr addrspace(6) %0, i64 %108
  %110 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %109, i32 0, i32 3, i32 0)
  %111 = add i64 %106, 8
  %112 = mul i64 %107, 4
  %113 = getelementptr i8, ptr addrspace(6) %0, i64 %112
  %114 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %113, i32 0, i32 3, i32 0)
  %115 = add i64 %106, 12
  %116 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %92, <64 x float> %105, <256 x i1> %24)
  %117 = mul i64 %101, 160
  %118 = add i64 %55, %117
  %119 = add i64 %118, 64
  %120 = add i64 %118, 96
  %121 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %93, <64 x float> %105, <256 x i1> %24)
  %122 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %94, <64 x float> %105, <256 x i1> %24)
  %123 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %116, <64 x float> %57, <64 x float> %110, <256 x i1> %24)
  %124 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %121, <64 x float> %69, <64 x float> %110, <256 x i1> %24)
  %125 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %122, <64 x float> %81, <64 x float> %110, <256 x i1> %24)
  %126 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %123, <64 x float> %60, <64 x float> %114, <256 x i1> %24)
  %127 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %124, <64 x float> %72, <64 x float> %114, <256 x i1> %24)
  %128 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %125, <64 x float> %84, <64 x float> %114, <256 x i1> %24)
  %129 = mul i64 %111, 4
  %130 = getelementptr i8, ptr addrspace(6) %0, i64 %129
  %131 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %130, i32 0, i32 3, i32 0)
  %132 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %126, <64 x float> %63, <64 x float> %131, <256 x i1> %24)
  %133 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %127, <64 x float> %75, <64 x float> %131, <256 x i1> %24)
  %134 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %128, <64 x float> %87, <64 x float> %131, <256 x i1> %24)
  %135 = mul i64 %115, 4
  %136 = getelementptr i8, ptr addrspace(6) %0, i64 %135
  %137 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %136, i32 0, i32 3, i32 0)
  %138 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %132, <64 x float> %66, <64 x float> %137, <256 x i1> %24)
  %139 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %133, <64 x float> %78, <64 x float> %137, <256 x i1> %24)
  %140 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %134, <64 x float> %90, <64 x float> %137, <256 x i1> %24)
  %141 = mul i64 %118, 4
  %142 = getelementptr i8, ptr addrspace(6) %3, i64 %141
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %138, ptr addrspace(6) %142, i32 0, i32 2, i32 0, <256 x i1> %24)
  %143 = mul i64 %119, 4
  %144 = getelementptr i8, ptr addrspace(6) %3, i64 %143
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %139, ptr addrspace(6) %144, i32 0, i32 2, i32 0, <256 x i1> %24)
  call void @llvm.hivm.mem.bar.vst.vst()
  %145 = mul i64 %120, 4
  %146 = getelementptr i8, ptr addrspace(6) %3, i64 %145
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %140, ptr addrspace(6) %146, i32 0, i32 2, i32 0, <256 x i1> %24)
  %147 = add i16 %98, 1
  br label %97

148:                                              ; preds = %97
  %149 = add i16 %27, 1
  br label %26

150:                                              ; preds = %26
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %150
  %151 = add i64 %6, 1
  br label %5, !llvm.loop !1

152:                                              ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
