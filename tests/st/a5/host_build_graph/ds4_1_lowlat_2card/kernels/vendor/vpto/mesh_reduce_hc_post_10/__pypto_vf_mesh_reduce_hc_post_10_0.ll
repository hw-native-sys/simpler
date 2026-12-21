; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_mesh_reduce_hc_post_10_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 12800
  %4 = getelementptr float, ptr addrspace(6) %0, i64 6656
  %5 = getelementptr float, ptr addrspace(6) %0, i64 6664
  %6 = getelementptr float, ptr addrspace(6) %0, i64 6680
  %7 = getelementptr float, ptr addrspace(6) %0, i64 7704
  %8 = getelementptr bfloat, ptr addrspace(6) %0, i64 15424
  %9 = getelementptr float, ptr addrspace(6) %0, i64 7856
  br label %10

10:                                               ; preds = %aivscope.latch, %2
  %11 = phi i64 [ %134, %aivscope.latch ], [ 0, %2 ]
  %12 = icmp slt i64 %11, 1
  br i1 %12, label %13, label %135

13:                                               ; preds = %10
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %15 = getelementptr float, ptr addrspace(6) %0, i64 0
  %16 = getelementptr float, ptr addrspace(6) %0, i64 256
  %17 = getelementptr float, ptr addrspace(6) %0, i64 512
  %18 = getelementptr float, ptr addrspace(6) %0, i64 768
  %19 = getelementptr float, ptr addrspace(6) %6, i64 0
  %20 = getelementptr float, ptr addrspace(6) %6, i64 256
  %21 = getelementptr float, ptr addrspace(6) %6, i64 512
  %22 = getelementptr float, ptr addrspace(6) %6, i64 768
  %23 = getelementptr bfloat, ptr addrspace(6) %8, i64 0
  %24 = mul i64 %1, 256
  %25 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %26 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %14, i32 1)
  br label %27

27:                                               ; preds = %41, %13
  %28 = phi i16 [ %130, %41 ], [ 0, %13 ]
  %29 = phi <64 x float> [ %129, %41 ], [ %26, %13 ]
  %30 = phi <64 x float> [ %123, %41 ], [ %26, %13 ]
  %31 = phi ptr addrspace(6) [ %51, %41 ], [ %15, %13 ]
  %32 = phi ptr addrspace(6) [ %55, %41 ], [ %16, %13 ]
  %33 = phi ptr addrspace(6) [ %59, %41 ], [ %17, %13 ]
  %34 = phi ptr addrspace(6) [ %63, %41 ], [ %18, %13 ]
  %35 = phi ptr addrspace(6) [ %71, %41 ], [ %19, %13 ]
  %36 = phi ptr addrspace(6) [ %87, %41 ], [ %20, %13 ]
  %37 = phi ptr addrspace(6) [ %103, %41 ], [ %21, %13 ]
  %38 = phi ptr addrspace(6) [ %119, %41 ], [ %22, %13 ]
  %39 = phi ptr addrspace(6) [ %127, %41 ], [ %23, %13 ]
  %40 = icmp slt i16 %28, 4
  br i1 %40, label %41, label %131

41:                                               ; preds = %27
  %42 = sext i16 %28 to i64
  %43 = mul i64 %42, 64
  %44 = add i64 %24, %43
  %45 = mul i64 %44, 2
  %46 = getelementptr i8, ptr addrspace(6) %3, i64 %45
  %47 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %46, i32 0, i32 14, i32 0)
  %48 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 0, i32 3, i32 0)
  %49 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %31, i32 256, i32 0, i32 1)
  %50 = extractvalue { <64 x float>, ptr addrspace(6) } %49, 0
  %51 = extractvalue { <64 x float>, ptr addrspace(6) } %49, 1
  %52 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 0, i32 3, i32 0)
  %53 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %32, i32 256, i32 0, i32 1)
  %54 = extractvalue { <64 x float>, ptr addrspace(6) } %53, 0
  %55 = extractvalue { <64 x float>, ptr addrspace(6) } %53, 1
  %56 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 16, i32 3, i32 0)
  %57 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %33, i32 256, i32 0, i32 1)
  %58 = extractvalue { <64 x float>, ptr addrspace(6) } %57, 0
  %59 = extractvalue { <64 x float>, ptr addrspace(6) } %57, 1
  %60 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 32, i32 3, i32 0)
  %61 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %34, i32 256, i32 0, i32 1)
  %62 = extractvalue { <64 x float>, ptr addrspace(6) } %61, 0
  %63 = extractvalue { <64 x float>, ptr addrspace(6) } %61, 1
  %64 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 48, i32 3, i32 0)
  %65 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %47, <256 x i1> %25, i32 0)
  %66 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %48, <256 x i1> %14)
  %67 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %66, <64 x float> %50, <64 x float> %52, <256 x i1> %14)
  %68 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %67, <64 x float> %54, <64 x float> %56, <256 x i1> %14)
  %69 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %68, <64 x float> %58, <64 x float> %60, <256 x i1> %14)
  %70 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %69, <64 x float> %62, <64 x float> %64, <256 x i1> %14)
  %71 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %70, ptr addrspace(6) %35, i32 256, i32 2, i32 1, <256 x i1> %14)
  %72 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 4, i32 3, i32 0)
  %73 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 4, i32 3, i32 0)
  %74 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 20, i32 3, i32 0)
  %75 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 36, i32 3, i32 0)
  %76 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 52, i32 3, i32 0)
  %77 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %7, i32 0, i32 3, i32 0)
  %78 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %70, <64 x float> %70, <256 x i1> %14)
  %79 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %70, <64 x float> %77, <256 x i1> %14)
  %80 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %72, <256 x i1> %14)
  %81 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %30, <64 x float> %78, <256 x i1> %14)
  %82 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %80, <64 x float> %50, <64 x float> %73, <256 x i1> %14)
  %83 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %26, <64 x float> %79, <256 x i1> %14)
  %84 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %82, <64 x float> %54, <64 x float> %74, <256 x i1> %14)
  %85 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %84, <64 x float> %58, <64 x float> %75, <256 x i1> %14)
  %86 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %85, <64 x float> %62, <64 x float> %76, <256 x i1> %14)
  %87 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %86, ptr addrspace(6) %36, i32 256, i32 2, i32 1, <256 x i1> %14)
  %88 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 8, i32 3, i32 0)
  %89 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 8, i32 3, i32 0)
  %90 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 24, i32 3, i32 0)
  %91 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 40, i32 3, i32 0)
  %92 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 56, i32 3, i32 0)
  %93 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %7, i32 4, i32 3, i32 0)
  %94 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %88, <256 x i1> %14)
  %95 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %86, <64 x float> %93, <256 x i1> %14)
  %96 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %86, <64 x float> %86, <256 x i1> %14)
  %97 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %94, <64 x float> %50, <64 x float> %89, <256 x i1> %14)
  %98 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %83, <64 x float> %95, <256 x i1> %14)
  %99 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %81, <64 x float> %96, <256 x i1> %14)
  %100 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %97, <64 x float> %54, <64 x float> %90, <256 x i1> %14)
  %101 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %100, <64 x float> %58, <64 x float> %91, <256 x i1> %14)
  %102 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %101, <64 x float> %62, <64 x float> %92, <256 x i1> %14)
  %103 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %102, ptr addrspace(6) %37, i32 256, i32 2, i32 1, <256 x i1> %14)
  %104 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 12, i32 3, i32 0)
  %105 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 12, i32 3, i32 0)
  %106 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 28, i32 3, i32 0)
  %107 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 44, i32 3, i32 0)
  %108 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 60, i32 3, i32 0)
  %109 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %7, i32 8, i32 3, i32 0)
  %110 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %65, <64 x float> %104, <256 x i1> %14)
  %111 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %102, <64 x float> %109, <256 x i1> %14)
  %112 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %102, <64 x float> %102, <256 x i1> %14)
  %113 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %110, <64 x float> %50, <64 x float> %105, <256 x i1> %14)
  %114 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %98, <64 x float> %111, <256 x i1> %14)
  %115 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %99, <64 x float> %112, <256 x i1> %14)
  %116 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %113, <64 x float> %54, <64 x float> %106, <256 x i1> %14)
  %117 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %116, <64 x float> %58, <64 x float> %107, <256 x i1> %14)
  %118 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %117, <64 x float> %62, <64 x float> %108, <256 x i1> %14)
  %119 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %118, ptr addrspace(6) %38, i32 256, i32 2, i32 1, <256 x i1> %14)
  %120 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %7, i32 12, i32 3, i32 0)
  %121 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %118, <64 x float> %118, <256 x i1> %14)
  %122 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %118, <64 x float> %120, <256 x i1> %14)
  %123 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %115, <64 x float> %121, <256 x i1> %14)
  %124 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %114, <64 x float> %122, <256 x i1> %14)
  %125 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %124, <256 x i1> %14, i32 0, i32 0, i32 0)
  %126 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %125, <256 x i1> %25, i32 0)
  %127 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %125, ptr addrspace(6) %39, i32 128, i32 7, i32 1, <256 x i1> %14)
  %128 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %126, <64 x float> %126, <256 x i1> %14)
  %129 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %29, <64 x float> %128, <256 x i1> %14)
  %130 = add i16 %28, 1
  br label %27

131:                                              ; preds = %27
  %132 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %29, <256 x i1> %14)
  %133 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %30, <256 x i1> %14)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %132, ptr addrspace(6) %9, i32 0, i32 5, i32 0, <256 x i1> undef)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %133, ptr addrspace(6) %9, i32 4, i32 5, i32 0, <256 x i1> undef)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %131
  %134 = add i64 %11, 1
  br label %10, !llvm.loop !1

135:                                              ; preds = %10
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
