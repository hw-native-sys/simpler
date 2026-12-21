; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_dspark_rejection_sample_0(ptr addrspace(6) %0, float %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 6464
  %4 = getelementptr float, ptr addrspace(6) %0, i64 19656
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %33, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %34

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = getelementptr float, ptr addrspace(6) %0, i64 0
  %11 = getelementptr float, ptr addrspace(6) %3, i64 0
  %12 = getelementptr float, ptr addrspace(6) %4, i64 0
  %13 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float %1, <256 x i1> %9, i32 1)
  br label %14

14:                                               ; preds = %20, %8
  %15 = phi i16 [ %31, %20 ], [ 0, %8 ]
  %16 = phi ptr addrspace(6) [ %26, %20 ], [ %10, %8 ]
  %17 = phi ptr addrspace(6) [ %23, %20 ], [ %11, %8 ]
  %18 = phi ptr addrspace(6) [ %30, %20 ], [ %12, %8 ]
  %19 = icmp slt i16 %15, 101
  br i1 %19, label %20, label %32

20:                                               ; preds = %14
  %21 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %17, i32 256, i32 0, i32 1)
  %22 = extractvalue { <64 x float>, ptr addrspace(6) } %21, 0
  %23 = extractvalue { <64 x float>, ptr addrspace(6) } %21, 1
  %24 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %16, i32 256, i32 0, i32 1)
  %25 = extractvalue { <64 x float>, ptr addrspace(6) } %24, 0
  %26 = extractvalue { <64 x float>, ptr addrspace(6) } %24, 1
  %27 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %22, <64 x float> %13, <256 x i1> %9)
  %28 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %25, <64 x float> %27, <256 x i1> %9)
  %29 = call <64 x float> @llvm.hivm.vmaxs.s.x.v64f32(<64 x float> %28, float 0.000000e+00, <256 x i1> %9)
  %30 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %29, ptr addrspace(6) %18, i32 256, i32 2, i32 1, <256 x i1> %9)
  %31 = add i16 %15, 1
  br label %14

32:                                               ; preds = %14
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %32
  %33 = add i64 %6, 1
  br label %5, !llvm.loop !1

34:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
