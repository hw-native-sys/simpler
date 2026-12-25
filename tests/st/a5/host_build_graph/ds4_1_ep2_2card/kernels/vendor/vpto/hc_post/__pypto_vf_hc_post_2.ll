; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float>, <64 x float>, <64 x float>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_hc_post_2(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 21784
  %3 = getelementptr float, ptr addrspace(6) %0, i64 20480
  %4 = getelementptr float, ptr addrspace(6) %0, i64 10240
  %5 = getelementptr float, ptr addrspace(6) %0, i64 32024
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %96, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %97

9:                                                ; preds = %6
  %10 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %11 = getelementptr float, ptr addrspace(6) %2, i64 0
  %12 = getelementptr float, ptr addrspace(6) %2, i64 2560
  %13 = getelementptr float, ptr addrspace(6) %2, i64 5120
  %14 = getelementptr float, ptr addrspace(6) %2, i64 7680
  %15 = getelementptr float, ptr addrspace(6) %5, i64 0
  %16 = getelementptr float, ptr addrspace(6) %5, i64 2560
  %17 = getelementptr float, ptr addrspace(6) %5, i64 5120
  %18 = getelementptr float, ptr addrspace(6) %5, i64 7680
  %19 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %20 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %21

21:                                               ; preds = %33, %9
  %22 = phi i16 [ %94, %33 ], [ 0, %9 ]
  %23 = phi ptr addrspace(6) [ %36, %33 ], [ %10, %9 ]
  %24 = phi ptr addrspace(6) [ %40, %33 ], [ %11, %9 ]
  %25 = phi ptr addrspace(6) [ %44, %33 ], [ %12, %9 ]
  %26 = phi ptr addrspace(6) [ %48, %33 ], [ %13, %9 ]
  %27 = phi ptr addrspace(6) [ %52, %33 ], [ %14, %9 ]
  %28 = phi ptr addrspace(6) [ %60, %33 ], [ %15, %9 ]
  %29 = phi ptr addrspace(6) [ %71, %33 ], [ %16, %9 ]
  %30 = phi ptr addrspace(6) [ %82, %33 ], [ %17, %9 ]
  %31 = phi ptr addrspace(6) [ %93, %33 ], [ %18, %9 ]
  %32 = icmp slt i16 %22, 40
  br i1 %32, label %33, label %95

33:                                               ; preds = %21
  %34 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %23, i32 128, i32 14, i32 1)
  %35 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %34, 0
  %36 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %34, 1
  %37 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 0, i32 3, i32 0)
  %38 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %24, i32 256, i32 0, i32 1)
  %39 = extractvalue { <64 x float>, ptr addrspace(6) } %38, 0
  %40 = extractvalue { <64 x float>, ptr addrspace(6) } %38, 1
  %41 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 0, i32 3, i32 0)
  %42 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %25, i32 256, i32 0, i32 1)
  %43 = extractvalue { <64 x float>, ptr addrspace(6) } %42, 0
  %44 = extractvalue { <64 x float>, ptr addrspace(6) } %42, 1
  %45 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 16, i32 3, i32 0)
  %46 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %26, i32 256, i32 0, i32 1)
  %47 = extractvalue { <64 x float>, ptr addrspace(6) } %46, 0
  %48 = extractvalue { <64 x float>, ptr addrspace(6) } %46, 1
  %49 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 32, i32 3, i32 0)
  %50 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %27, i32 256, i32 0, i32 1)
  %51 = extractvalue { <64 x float>, ptr addrspace(6) } %50, 0
  %52 = extractvalue { <64 x float>, ptr addrspace(6) } %50, 1
  %53 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 48, i32 3, i32 0)
  %54 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %35, <256 x i1> %20, i32 0)
  %55 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %37, <256 x i1> %19)
  %56 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %55, <64 x float> %39, <64 x float> %41, <256 x i1> %19)
  %57 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %56, <64 x float> %43, <64 x float> %45, <256 x i1> %19)
  %58 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %57, <64 x float> %47, <64 x float> %49, <256 x i1> %19)
  %59 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %58, <64 x float> %51, <64 x float> %53, <256 x i1> %19)
  %60 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %59, ptr addrspace(6) %28, i32 256, i32 2, i32 1, <256 x i1> %19)
  %61 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 4, i32 3, i32 0)
  %62 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 4, i32 3, i32 0)
  %63 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 20, i32 3, i32 0)
  %64 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 36, i32 3, i32 0)
  %65 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 52, i32 3, i32 0)
  %66 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %61, <256 x i1> %19)
  %67 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %66, <64 x float> %39, <64 x float> %62, <256 x i1> %19)
  %68 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %67, <64 x float> %43, <64 x float> %63, <256 x i1> %19)
  %69 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %68, <64 x float> %47, <64 x float> %64, <256 x i1> %19)
  %70 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %69, <64 x float> %51, <64 x float> %65, <256 x i1> %19)
  %71 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %70, ptr addrspace(6) %29, i32 256, i32 2, i32 1, <256 x i1> %19)
  %72 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 8, i32 3, i32 0)
  %73 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 8, i32 3, i32 0)
  %74 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 24, i32 3, i32 0)
  %75 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 40, i32 3, i32 0)
  %76 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 56, i32 3, i32 0)
  %77 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %72, <256 x i1> %19)
  %78 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %77, <64 x float> %39, <64 x float> %73, <256 x i1> %19)
  %79 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %78, <64 x float> %43, <64 x float> %74, <256 x i1> %19)
  %80 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %79, <64 x float> %47, <64 x float> %75, <256 x i1> %19)
  %81 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %80, <64 x float> %51, <64 x float> %76, <256 x i1> %19)
  %82 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %81, ptr addrspace(6) %30, i32 256, i32 2, i32 1, <256 x i1> %19)
  %83 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 12, i32 3, i32 0)
  %84 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 12, i32 3, i32 0)
  %85 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 28, i32 3, i32 0)
  %86 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 44, i32 3, i32 0)
  %87 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %4, i32 60, i32 3, i32 0)
  %88 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %54, <64 x float> %83, <256 x i1> %19)
  %89 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %88, <64 x float> %39, <64 x float> %84, <256 x i1> %19)
  %90 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %89, <64 x float> %43, <64 x float> %85, <256 x i1> %19)
  %91 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %90, <64 x float> %47, <64 x float> %86, <256 x i1> %19)
  %92 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %91, <64 x float> %51, <64 x float> %87, <256 x i1> %19)
  %93 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %92, ptr addrspace(6) %31, i32 256, i32 2, i32 1, <256 x i1> %19)
  %94 = add i16 %22, 1
  br label %21

95:                                               ; preds = %21
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %95
  %96 = add i64 %7, 1
  br label %6, !llvm.loop !1

97:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
