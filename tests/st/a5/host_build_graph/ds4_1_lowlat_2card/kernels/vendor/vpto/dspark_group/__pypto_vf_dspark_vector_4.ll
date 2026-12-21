; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vcmax.s.x.v64i32(<64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcmax.u.x.v64i32(<64 x i32>, <256 x i1>)

define void @__pypto_vf_dspark_vector_4(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i32, ptr addrspace(6) %0, i64 16480
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %33, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %34

6:                                                ; preds = %3
  %7 = getelementptr i32, ptr addrspace(6) %2, i64 0
  %8 = getelementptr i32, ptr addrspace(6) %0, i64 0
  %9 = getelementptr i32, ptr addrspace(6) %0, i64 1
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  br label %12

12:                                               ; preds = %18, %6
  %13 = phi i16 [ %31, %18 ], [ 0, %6 ]
  %14 = phi ptr addrspace(6) [ %26, %18 ], [ %7, %6 ]
  %15 = phi ptr addrspace(6) [ %23, %18 ], [ %8, %6 ]
  %16 = phi ptr addrspace(6) [ %30, %18 ], [ %9, %6 ]
  %17 = icmp slt i16 %13, 2
  br i1 %17, label %18, label %32

18:                                               ; preds = %12
  %19 = call { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6) %14, i32 128, i32 0, i32 1)
  %20 = extractvalue { <64 x i32>, ptr addrspace(6) } %19, 0
  %21 = extractvalue { <64 x i32>, ptr addrspace(6) } %19, 1
  %22 = call <64 x i32> @llvm.hivm.vcmax.s.x.v64i32(<64 x i32> %20, <256 x i1> %10)
  %23 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %22, ptr addrspace(6) %15, i32 8, i32 5, i32 1, <256 x i1> undef)
  %24 = call { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6) %14, i32 128, i32 3, i32 1)
  %25 = extractvalue { <64 x i32>, ptr addrspace(6) } %24, 0
  %26 = extractvalue { <64 x i32>, ptr addrspace(6) } %24, 1
  %27 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %25, <64 x i32> %11, <256 x i1> %10)
  %28 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %20, <64 x i32> %27, <256 x i1> %10)
  %29 = call <64 x i32> @llvm.hivm.vcmax.u.x.v64i32(<64 x i32> %28, <256 x i1> %10)
  %30 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %29, ptr addrspace(6) %16, i32 8, i32 5, i32 1, <256 x i1> undef)
  %31 = add i16 %13, 1
  br label %12

32:                                               ; preds = %12
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %32
  %33 = add i64 %4, 1
  br label %3, !llvm.loop !1

34:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
