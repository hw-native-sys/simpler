; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__sparse_swa_vector_3(ptr addrspace(6) %0, i32 %1, i32 %2, i32 %3) #0 {
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 64
  br label %6

6:                                                ; preds = %aivscope.latch, %4
  %7 = phi i64 [ %28, %aivscope.latch ], [ 0, %4 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %29

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %12 = sub i32 %3, %1
  %13 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %2, i32 0)
  %14 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %12, i32 0)
  %15 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %10, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  %18 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %10, i32 1)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %10, i32 1)
  %20 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %11, <64 x i32> %16, <256 x i1> %10)
  %21 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %15, <64 x i32> %17, <256 x i1> %10)
  %22 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %13, <64 x i32> %14, <256 x i1> %20)
  %23 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32> %15, <64 x i32> %22, <256 x i1> %10)
  %24 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %23, <256 x i1> %21, <256 x i1> %10)
  %25 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %17, <64 x i32> %18, <256 x i1> %24)
  %26 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %25, <64 x i32> %19, <256 x i1> %21)
  %27 = call <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32> %26, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %27, ptr addrspace(6) %5, i32 0, i32 5, i32 0, <256 x i1> undef)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %9
  %28 = add i64 %7, 1
  br label %6, !llvm.loop !1

29:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
