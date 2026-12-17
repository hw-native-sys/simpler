; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_markov_proposal_sample_3_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 12928
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 25856
  %4 = getelementptr float, ptr addrspace(6) %0, i64 19648
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %60, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %61

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = getelementptr bfloat, ptr addrspace(6) %2, i64 0
  %11 = getelementptr float, ptr addrspace(6) %0, i64 0
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 6)
  %13 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %14 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %9, i32 1)
  br label %15

15:                                               ; preds = %21, %8
  %16 = phi i16 [ %31, %21 ], [ 0, %8 ]
  %17 = phi <64 x float> [ %30, %21 ], [ %14, %8 ]
  %18 = phi ptr addrspace(6) [ %24, %21 ], [ %10, %8 ]
  %19 = phi ptr addrspace(6) [ %27, %21 ], [ %11, %8 ]
  %20 = icmp slt i16 %16, 80
  br i1 %20, label %21, label %32

21:                                               ; preds = %15
  %22 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %18, i32 128, i32 14, i32 1)
  %23 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %22, 0
  %24 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %22, 1
  %25 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %19, i32 256, i32 0, i32 1)
  %26 = extractvalue { <64 x float>, ptr addrspace(6) } %25, 0
  %27 = extractvalue { <64 x float>, ptr addrspace(6) } %25, 1
  %28 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %23, <256 x i1> %13, i32 0)
  %29 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %28, <64 x float> %26, <256 x i1> %9)
  %30 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %17, <64 x float> %29, <256 x i1> %9)
  %31 = add i16 %16, 1
  br label %15

32:                                               ; preds = %15
  %33 = getelementptr bfloat, ptr addrspace(6) %3, i64 0
  %34 = getelementptr float, ptr addrspace(6) %0, i64 5120
  br label %35

35:                                               ; preds = %41, %32
  %36 = phi i16 [ %51, %41 ], [ 0, %32 ]
  %37 = phi <64 x float> [ %50, %41 ], [ %17, %32 ]
  %38 = phi ptr addrspace(6) [ %44, %41 ], [ %33, %32 ]
  %39 = phi ptr addrspace(6) [ %47, %41 ], [ %34, %32 ]
  %40 = icmp slt i16 %36, 4
  br i1 %40, label %41, label %52

41:                                               ; preds = %35
  %42 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %38, i32 128, i32 14, i32 1)
  %43 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %42, 0
  %44 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %42, 1
  %45 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %39, i32 256, i32 0, i32 1)
  %46 = extractvalue { <64 x float>, ptr addrspace(6) } %45, 0
  %47 = extractvalue { <64 x float>, ptr addrspace(6) } %45, 1
  %48 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %43, <256 x i1> %13, i32 0)
  %49 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %48, <64 x float> %46, <256 x i1> %9)
  %50 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %37, <64 x float> %49, <256 x i1> %9)
  %51 = add i16 %36, 1
  br label %35

52:                                               ; preds = %35
  %53 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %37, <256 x i1> %9)
  %54 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %9, i32 1)
  %55 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %53, <256 x i1> %9, i32 1)
  %56 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %55, float -1.000000e+00, <256 x i1> %9)
  %57 = call <64 x float> @llvm.hivm.vexp.x.v64f32(<64 x float> %56, <256 x i1> %9)
  %58 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %57, float 1.000000e+00, <256 x i1> %9)
  %59 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %54, <64 x float> %58, <256 x i1> %9)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %59, ptr addrspace(6) %4, i32 0, i32 2, i32 0, <256 x i1> %12)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %52
  %60 = add i64 %6, 1
  br label %5, !llvm.loop !1

61:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
