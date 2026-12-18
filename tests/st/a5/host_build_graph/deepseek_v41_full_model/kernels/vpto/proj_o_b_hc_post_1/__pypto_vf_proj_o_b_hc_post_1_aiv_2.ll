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

define void @__pypto_vf_proj_o_b_hc_post_1_aiv_2(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 1280
  %3 = getelementptr float, ptr addrspace(6) %0, i64 3840
  %4 = getelementptr float, ptr addrspace(6) %0, i64 29440
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %152, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %153

8:                                                ; preds = %5
  %9 = getelementptr bfloat, ptr addrspace(6) %2, i64 2560
  %10 = getelementptr float, ptr addrspace(6) %3, i64 10240
  %11 = getelementptr float, ptr addrspace(6) %3, i64 10400
  %12 = getelementptr float, ptr addrspace(6) %3, i64 10560
  %13 = getelementptr float, ptr addrspace(6) %3, i64 10720
  %14 = getelementptr bfloat, ptr addrspace(6) %2, i64 2624
  %15 = getelementptr float, ptr addrspace(6) %3, i64 10304
  %16 = getelementptr float, ptr addrspace(6) %3, i64 10464
  %17 = getelementptr float, ptr addrspace(6) %3, i64 10624
  %18 = getelementptr float, ptr addrspace(6) %3, i64 10784
  %19 = getelementptr bfloat, ptr addrspace(6) %2, i64 2656
  %20 = getelementptr float, ptr addrspace(6) %3, i64 10336
  %21 = getelementptr float, ptr addrspace(6) %3, i64 10496
  %22 = getelementptr float, ptr addrspace(6) %3, i64 10656
  %23 = getelementptr float, ptr addrspace(6) %3, i64 10816
  %24 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %25 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %26

26:                                               ; preds = %149, %8
  %27 = phi i16 [ %150, %149 ], [ 0, %8 ]
  %28 = phi ptr addrspace(6) [ %47, %149 ], [ %9, %8 ]
  %29 = phi ptr addrspace(6) [ %59, %149 ], [ %10, %8 ]
  %30 = phi ptr addrspace(6) [ %62, %149 ], [ %11, %8 ]
  %31 = phi ptr addrspace(6) [ %65, %149 ], [ %12, %8 ]
  %32 = phi ptr addrspace(6) [ %68, %149 ], [ %13, %8 ]
  %33 = phi ptr addrspace(6) [ %50, %149 ], [ %14, %8 ]
  %34 = phi ptr addrspace(6) [ %71, %149 ], [ %15, %8 ]
  %35 = phi ptr addrspace(6) [ %74, %149 ], [ %16, %8 ]
  %36 = phi ptr addrspace(6) [ %77, %149 ], [ %17, %8 ]
  %37 = phi ptr addrspace(6) [ %80, %149 ], [ %18, %8 ]
  %38 = phi ptr addrspace(6) [ %53, %149 ], [ %19, %8 ]
  %39 = phi ptr addrspace(6) [ %83, %149 ], [ %20, %8 ]
  %40 = phi ptr addrspace(6) [ %86, %149 ], [ %21, %8 ]
  %41 = phi ptr addrspace(6) [ %89, %149 ], [ %22, %8 ]
  %42 = phi ptr addrspace(6) [ %92, %149 ], [ %23, %8 ]
  %43 = icmp slt i16 %27, 8
  br i1 %43, label %44, label %151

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
  %55 = add i64 %54, 16
  %56 = mul i64 %55, 640
  %57 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %29, i32 2560, i32 0, i32 1)
  %58 = extractvalue { <64 x float>, ptr addrspace(6) } %57, 0
  %59 = extractvalue { <64 x float>, ptr addrspace(6) } %57, 1
  %60 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %30, i32 2560, i32 0, i32 1)
  %61 = extractvalue { <64 x float>, ptr addrspace(6) } %60, 0
  %62 = extractvalue { <64 x float>, ptr addrspace(6) } %60, 1
  %63 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %31, i32 2560, i32 0, i32 1)
  %64 = extractvalue { <64 x float>, ptr addrspace(6) } %63, 0
  %65 = extractvalue { <64 x float>, ptr addrspace(6) } %63, 1
  %66 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %32, i32 2560, i32 0, i32 1)
  %67 = extractvalue { <64 x float>, ptr addrspace(6) } %66, 0
  %68 = extractvalue { <64 x float>, ptr addrspace(6) } %66, 1
  %69 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %34, i32 2560, i32 0, i32 1)
  %70 = extractvalue { <64 x float>, ptr addrspace(6) } %69, 0
  %71 = extractvalue { <64 x float>, ptr addrspace(6) } %69, 1
  %72 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %35, i32 2560, i32 0, i32 1)
  %73 = extractvalue { <64 x float>, ptr addrspace(6) } %72, 0
  %74 = extractvalue { <64 x float>, ptr addrspace(6) } %72, 1
  %75 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %36, i32 2560, i32 0, i32 1)
  %76 = extractvalue { <64 x float>, ptr addrspace(6) } %75, 0
  %77 = extractvalue { <64 x float>, ptr addrspace(6) } %75, 1
  %78 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %37, i32 2560, i32 0, i32 1)
  %79 = extractvalue { <64 x float>, ptr addrspace(6) } %78, 0
  %80 = extractvalue { <64 x float>, ptr addrspace(6) } %78, 1
  %81 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %39, i32 2560, i32 0, i32 1)
  %82 = extractvalue { <64 x float>, ptr addrspace(6) } %81, 0
  %83 = extractvalue { <64 x float>, ptr addrspace(6) } %81, 1
  %84 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %40, i32 2560, i32 0, i32 1)
  %85 = extractvalue { <64 x float>, ptr addrspace(6) } %84, 0
  %86 = extractvalue { <64 x float>, ptr addrspace(6) } %84, 1
  %87 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %41, i32 2560, i32 0, i32 1)
  %88 = extractvalue { <64 x float>, ptr addrspace(6) } %87, 0
  %89 = extractvalue { <64 x float>, ptr addrspace(6) } %87, 1
  %90 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %42, i32 2560, i32 0, i32 1)
  %91 = extractvalue { <64 x float>, ptr addrspace(6) } %90, 0
  %92 = extractvalue { <64 x float>, ptr addrspace(6) } %90, 1
  %93 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %46, <256 x i1> %25, i32 0)
  %94 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %49, <256 x i1> %25, i32 0)
  %95 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %52, <256 x i1> %25, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  %96 = mul i64 %55, 8
  %97 = mul i64 %55, 16
  br label %98

98:                                               ; preds = %101, %44
  %99 = phi i16 [ %148, %101 ], [ 0, %44 ]
  %100 = icmp slt i16 %99, 4
  br i1 %100, label %101, label %149

101:                                              ; preds = %98
  %102 = sext i16 %99 to i64
  %103 = add i64 %96, %102
  %104 = mul i64 %103, 4
  %105 = getelementptr i8, ptr addrspace(6) %4, i64 %104
  %106 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %105, i32 0, i32 3, i32 0)
  %107 = add i64 %97, %102
  %108 = add i64 %107, 4
  %109 = mul i64 %107, 4
  %110 = getelementptr i8, ptr addrspace(6) %0, i64 %109
  %111 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %110, i32 0, i32 3, i32 0)
  %112 = add i64 %107, 8
  %113 = mul i64 %108, 4
  %114 = getelementptr i8, ptr addrspace(6) %0, i64 %113
  %115 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %114, i32 0, i32 3, i32 0)
  %116 = add i64 %107, 12
  %117 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %93, <64 x float> %106, <256 x i1> %24)
  %118 = mul i64 %102, 160
  %119 = add i64 %56, %118
  %120 = add i64 %119, 64
  %121 = add i64 %119, 96
  %122 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %94, <64 x float> %106, <256 x i1> %24)
  %123 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %95, <64 x float> %106, <256 x i1> %24)
  %124 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %117, <64 x float> %58, <64 x float> %111, <256 x i1> %24)
  %125 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %122, <64 x float> %70, <64 x float> %111, <256 x i1> %24)
  %126 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %123, <64 x float> %82, <64 x float> %111, <256 x i1> %24)
  %127 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %124, <64 x float> %61, <64 x float> %115, <256 x i1> %24)
  %128 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %125, <64 x float> %73, <64 x float> %115, <256 x i1> %24)
  %129 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %126, <64 x float> %85, <64 x float> %115, <256 x i1> %24)
  %130 = mul i64 %112, 4
  %131 = getelementptr i8, ptr addrspace(6) %0, i64 %130
  %132 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %131, i32 0, i32 3, i32 0)
  %133 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %127, <64 x float> %64, <64 x float> %132, <256 x i1> %24)
  %134 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %128, <64 x float> %76, <64 x float> %132, <256 x i1> %24)
  %135 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %129, <64 x float> %88, <64 x float> %132, <256 x i1> %24)
  %136 = mul i64 %116, 4
  %137 = getelementptr i8, ptr addrspace(6) %0, i64 %136
  %138 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %137, i32 0, i32 3, i32 0)
  %139 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %133, <64 x float> %67, <64 x float> %138, <256 x i1> %24)
  %140 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %134, <64 x float> %79, <64 x float> %138, <256 x i1> %24)
  %141 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %135, <64 x float> %91, <64 x float> %138, <256 x i1> %24)
  %142 = mul i64 %119, 4
  %143 = getelementptr i8, ptr addrspace(6) %3, i64 %142
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %139, ptr addrspace(6) %143, i32 0, i32 2, i32 0, <256 x i1> %24)
  %144 = mul i64 %120, 4
  %145 = getelementptr i8, ptr addrspace(6) %3, i64 %144
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %140, ptr addrspace(6) %145, i32 0, i32 2, i32 0, <256 x i1> %24)
  call void @llvm.hivm.mem.bar.vst.vst()
  %146 = mul i64 %121, 4
  %147 = getelementptr i8, ptr addrspace(6) %3, i64 %146
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %141, ptr addrspace(6) %147, i32 0, i32 2, i32 0, <256 x i1> %24)
  %148 = add i16 %99, 1
  br label %98

149:                                              ; preds = %98
  %150 = add i16 %27, 1
  br label %26

151:                                              ; preds = %26
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %151
  %152 = add i64 %6, 1
  br label %5, !llvm.loop !1

153:                                              ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
