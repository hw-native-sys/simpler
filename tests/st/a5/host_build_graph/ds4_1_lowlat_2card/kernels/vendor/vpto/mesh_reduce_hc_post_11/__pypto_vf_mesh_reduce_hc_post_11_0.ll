; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_mesh_reduce_hc_post_11_0(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 14896
  %4 = getelementptr float, ptr addrspace(6) %0, i64 1048
  %5 = getelementptr float, ptr addrspace(6) %0, i64 8
  %6 = getelementptr float, ptr addrspace(6) %0, i64 24
  br label %7

7:                                                ; preds = %aivscope.latch, %2
  %8 = phi i64 [ %99, %aivscope.latch ], [ 0, %2 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %100

10:                                               ; preds = %7
  %11 = getelementptr float, ptr addrspace(6) %4, i64 0
  %12 = getelementptr float, ptr addrspace(6) %4, i64 256
  %13 = getelementptr float, ptr addrspace(6) %4, i64 512
  %14 = getelementptr float, ptr addrspace(6) %4, i64 768
  %15 = getelementptr float, ptr addrspace(6) %6, i64 0
  %16 = getelementptr float, ptr addrspace(6) %6, i64 256
  %17 = getelementptr float, ptr addrspace(6) %6, i64 512
  %18 = getelementptr float, ptr addrspace(6) %6, i64 768
  %19 = mul i64 %1, 256
  %20 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %21 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %22

22:                                               ; preds = %33, %10
  %23 = phi i16 [ %97, %33 ], [ 0, %10 ]
  %24 = phi ptr addrspace(6) [ %43, %33 ], [ %11, %10 ]
  %25 = phi ptr addrspace(6) [ %47, %33 ], [ %12, %10 ]
  %26 = phi ptr addrspace(6) [ %51, %33 ], [ %13, %10 ]
  %27 = phi ptr addrspace(6) [ %55, %33 ], [ %14, %10 ]
  %28 = phi ptr addrspace(6) [ %63, %33 ], [ %15, %10 ]
  %29 = phi ptr addrspace(6) [ %74, %33 ], [ %16, %10 ]
  %30 = phi ptr addrspace(6) [ %85, %33 ], [ %17, %10 ]
  %31 = phi ptr addrspace(6) [ %96, %33 ], [ %18, %10 ]
  %32 = icmp slt i16 %23, 4
  br i1 %32, label %33, label %98

33:                                               ; preds = %22
  %34 = sext i16 %23 to i64
  %35 = mul i64 %34, 64
  %36 = add i64 %19, %35
  %37 = mul i64 %36, 2
  %38 = getelementptr i8, ptr addrspace(6) %3, i64 %37
  %39 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %38, i32 0, i32 14, i32 0)
  %40 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 3, i32 0)
  %41 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %24, i32 256, i32 0, i32 1)
  %42 = extractvalue { <64 x float>, ptr addrspace(6) } %41, 0
  %43 = extractvalue { <64 x float>, ptr addrspace(6) } %41, 1
  %44 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 0, i32 3, i32 0)
  %45 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %25, i32 256, i32 0, i32 1)
  %46 = extractvalue { <64 x float>, ptr addrspace(6) } %45, 0
  %47 = extractvalue { <64 x float>, ptr addrspace(6) } %45, 1
  %48 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 16, i32 3, i32 0)
  %49 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %26, i32 256, i32 0, i32 1)
  %50 = extractvalue { <64 x float>, ptr addrspace(6) } %49, 0
  %51 = extractvalue { <64 x float>, ptr addrspace(6) } %49, 1
  %52 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 32, i32 3, i32 0)
  %53 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %27, i32 256, i32 0, i32 1)
  %54 = extractvalue { <64 x float>, ptr addrspace(6) } %53, 0
  %55 = extractvalue { <64 x float>, ptr addrspace(6) } %53, 1
  %56 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 48, i32 3, i32 0)
  %57 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %39, <256 x i1> %21, i32 0)
  %58 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %40, <256 x i1> %20)
  %59 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %58, <64 x float> %42, <64 x float> %44, <256 x i1> %20)
  %60 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %59, <64 x float> %46, <64 x float> %48, <256 x i1> %20)
  %61 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %60, <64 x float> %50, <64 x float> %52, <256 x i1> %20)
  %62 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %61, <64 x float> %54, <64 x float> %56, <256 x i1> %20)
  %63 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %62, ptr addrspace(6) %28, i32 256, i32 2, i32 1, <256 x i1> %20)
  %64 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 4, i32 3, i32 0)
  %65 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 4, i32 3, i32 0)
  %66 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 20, i32 3, i32 0)
  %67 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 36, i32 3, i32 0)
  %68 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 52, i32 3, i32 0)
  %69 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %64, <256 x i1> %20)
  %70 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %69, <64 x float> %42, <64 x float> %65, <256 x i1> %20)
  %71 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %70, <64 x float> %46, <64 x float> %66, <256 x i1> %20)
  %72 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %71, <64 x float> %50, <64 x float> %67, <256 x i1> %20)
  %73 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %72, <64 x float> %54, <64 x float> %68, <256 x i1> %20)
  %74 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %73, ptr addrspace(6) %29, i32 256, i32 2, i32 1, <256 x i1> %20)
  %75 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 8, i32 3, i32 0)
  %76 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 8, i32 3, i32 0)
  %77 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 24, i32 3, i32 0)
  %78 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 40, i32 3, i32 0)
  %79 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 56, i32 3, i32 0)
  %80 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %75, <256 x i1> %20)
  %81 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %80, <64 x float> %42, <64 x float> %76, <256 x i1> %20)
  %82 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %81, <64 x float> %46, <64 x float> %77, <256 x i1> %20)
  %83 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %82, <64 x float> %50, <64 x float> %78, <256 x i1> %20)
  %84 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %83, <64 x float> %54, <64 x float> %79, <256 x i1> %20)
  %85 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %84, ptr addrspace(6) %30, i32 256, i32 2, i32 1, <256 x i1> %20)
  %86 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 12, i32 3, i32 0)
  %87 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 12, i32 3, i32 0)
  %88 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 28, i32 3, i32 0)
  %89 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 44, i32 3, i32 0)
  %90 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %5, i32 60, i32 3, i32 0)
  %91 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %57, <64 x float> %86, <256 x i1> %20)
  %92 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %91, <64 x float> %42, <64 x float> %87, <256 x i1> %20)
  %93 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %92, <64 x float> %46, <64 x float> %88, <256 x i1> %20)
  %94 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %93, <64 x float> %50, <64 x float> %89, <256 x i1> %20)
  %95 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %94, <64 x float> %54, <64 x float> %90, <256 x i1> %20)
  %96 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %95, ptr addrspace(6) %31, i32 256, i32 2, i32 1, <256 x i1> %20)
  %97 = add i16 %23, 1
  br label %22

98:                                               ; preds = %22
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %98
  %99 = add i64 %8, 1
  br label %7, !llvm.loop !1

100:                                              ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
