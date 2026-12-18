; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__markov_proposal_vector_7(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 19648
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %25, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %26

6:                                                ; preds = %3
  %7 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 5)
  %8 = extractvalue { <256 x i1>, i32 } %7, 0
  %9 = extractvalue { <256 x i1>, i32 } %7, 1
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %12 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %10, i32 8, <256 x i1> %8)
  %13 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %11, i32 1)
  br label %14

14:                                               ; preds = %19, %6
  %15 = phi i16 [ %23, %19 ], [ 0, %6 ]
  %16 = phi <64 x float> [ %22, %19 ], [ %13, %6 ]
  %17 = phi <64 x i32> [ %21, %19 ], [ %12, %6 ]
  %18 = icmp slt i16 %15, 8
  br i1 %18, label %19, label %24

19:                                               ; preds = %14
  %20 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %17, <256 x i1> %8)
  %21 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %17, i32 1, <256 x i1> %8)
  %22 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %16, <64 x float> %20, <256 x i1> %8)
  %23 = add i16 %15, 1
  br label %14

24:                                               ; preds = %14
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %16, ptr addrspace(6) %2, i32 0, i32 2, i32 0, <256 x i1> %8)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %24
  %25 = add i64 %4, 1
  br label %3, !llvm.loop !1

26:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
