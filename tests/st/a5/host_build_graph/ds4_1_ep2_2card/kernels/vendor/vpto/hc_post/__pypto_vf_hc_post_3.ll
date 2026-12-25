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

define void @__pypto_vf_hc_post_3(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 21784
  %4 = getelementptr float, ptr addrspace(6) %0, i64 20480
  %5 = getelementptr float, ptr addrspace(6) %0, i64 10240
  %6 = getelementptr float, ptr addrspace(6) %0, i64 32024
  br label %7

7:                                                ; preds = %aivscope.latch, %2
  %8 = phi i64 [ %71, %aivscope.latch ], [ 0, %2 ]
  %9 = icmp slt i64 %8, 1
  br i1 %9, label %10, label %72

10:                                               ; preds = %7
  %11 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %12 = getelementptr float, ptr addrspace(6) %3, i64 0
  %13 = getelementptr float, ptr addrspace(6) %3, i64 2560
  %14 = getelementptr float, ptr addrspace(6) %3, i64 5120
  %15 = getelementptr float, ptr addrspace(6) %3, i64 7680
  %16 = getelementptr float, ptr addrspace(6) %6, i64 0
  %17 = add i64 %1, 4
  %18 = add i64 %1, 8
  %19 = add i64 %1, 12
  %20 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %21 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %22

22:                                               ; preds = %31, %10
  %23 = phi i16 [ %69, %31 ], [ 0, %10 ]
  %24 = phi ptr addrspace(6) [ %34, %31 ], [ %11, %10 ]
  %25 = phi ptr addrspace(6) [ %40, %31 ], [ %12, %10 ]
  %26 = phi ptr addrspace(6) [ %46, %31 ], [ %13, %10 ]
  %27 = phi ptr addrspace(6) [ %52, %31 ], [ %14, %10 ]
  %28 = phi ptr addrspace(6) [ %58, %31 ], [ %15, %10 ]
  %29 = phi ptr addrspace(6) [ %68, %31 ], [ %16, %10 ]
  %30 = icmp slt i16 %23, 40
  br i1 %30, label %31, label %70

31:                                               ; preds = %22
  %32 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %24, i32 128, i32 14, i32 1)
  %33 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %32, 0
  %34 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %32, 1
  %35 = mul i64 %1, 4
  %36 = getelementptr i8, ptr addrspace(6) %4, i64 %35
  %37 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %36, i32 0, i32 3, i32 0)
  %38 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %25, i32 256, i32 0, i32 1)
  %39 = extractvalue { <64 x float>, ptr addrspace(6) } %38, 0
  %40 = extractvalue { <64 x float>, ptr addrspace(6) } %38, 1
  %41 = mul i64 %1, 4
  %42 = getelementptr i8, ptr addrspace(6) %5, i64 %41
  %43 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %42, i32 0, i32 3, i32 0)
  %44 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %26, i32 256, i32 0, i32 1)
  %45 = extractvalue { <64 x float>, ptr addrspace(6) } %44, 0
  %46 = extractvalue { <64 x float>, ptr addrspace(6) } %44, 1
  %47 = mul i64 %17, 4
  %48 = getelementptr i8, ptr addrspace(6) %5, i64 %47
  %49 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %48, i32 0, i32 3, i32 0)
  %50 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %27, i32 256, i32 0, i32 1)
  %51 = extractvalue { <64 x float>, ptr addrspace(6) } %50, 0
  %52 = extractvalue { <64 x float>, ptr addrspace(6) } %50, 1
  %53 = mul i64 %18, 4
  %54 = getelementptr i8, ptr addrspace(6) %5, i64 %53
  %55 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %54, i32 0, i32 3, i32 0)
  %56 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %28, i32 256, i32 0, i32 1)
  %57 = extractvalue { <64 x float>, ptr addrspace(6) } %56, 0
  %58 = extractvalue { <64 x float>, ptr addrspace(6) } %56, 1
  %59 = mul i64 %19, 4
  %60 = getelementptr i8, ptr addrspace(6) %5, i64 %59
  %61 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %60, i32 0, i32 3, i32 0)
  %62 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %33, <256 x i1> %21, i32 0)
  %63 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %62, <64 x float> %37, <256 x i1> %20)
  %64 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %63, <64 x float> %39, <64 x float> %43, <256 x i1> %20)
  %65 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %64, <64 x float> %45, <64 x float> %49, <256 x i1> %20)
  %66 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %65, <64 x float> %51, <64 x float> %55, <256 x i1> %20)
  %67 = call <64 x float> @llvm.hivm.vmula.s.m.v64f32(<64 x float> %66, <64 x float> %57, <64 x float> %61, <256 x i1> %20)
  %68 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %67, ptr addrspace(6) %29, i32 256, i32 2, i32 1, <256 x i1> %20)
  %69 = add i16 %23, 1
  br label %22

70:                                               ; preds = %22
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %70
  %71 = add i64 %8, 1
  br label %7, !llvm.loop !1

72:                                               ; preds = %7
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
